// Standalone x64 probe. See probe_packed_storage.py for invocation and limits.
#define NOMINMAX
#include <windows.h>
#include <wrl/client.h>
#include <dxgi1_6.h>
#include <d3d12.h>
#include <dstorage.h>
#include <cuda.h>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using Clock = std::chrono::steady_clock;

static void check(long status, const char* operation) {
    if (status != 0) {
        char text[256];
        snprintf(text, sizeof(text), "%s failed (0x%08lx)", operation, status);
        throw std::runtime_error(text);
    }
}
#define CHECK(call) check((call), #call)

struct SharedHandle {
    HANDLE value = nullptr;
    ~SharedHandle() { if (value) CloseHandle(value); }
};

struct Probe {
    ComPtr<ID3D12Device> gpu;
    ComPtr<ID3D12Resource> buffer;
    ComPtr<ID3D12Fence> fence;
    ComPtr<IDStorageFactory> storage;
    ComPtr<IDStorageFile> file;
    ComPtr<IDStorageQueue> queue;
    ComPtr<IDStorageStatusArray> status;
    CUexternalMemory memory = nullptr;
    CUexternalSemaphore semaphore = nullptr;
    CUdeviceptr ptr = 0;
    CUstream stream = nullptr;

    ~Probe() {
        if (stream) cuStreamSynchronize(stream);
        if (ptr) cuMemFree(ptr);
        if (semaphore) cuDestroyExternalSemaphore(semaphore);
        if (memory) cuDestroyExternalMemory(memory);
        if (stream) cuStreamDestroy(stream);
    }

    void open(CUdevice device, const wchar_t* path, UINT size) {
        LUID id{};
        unsigned node = 0;
        CHECK(cuDeviceGetLuid(reinterpret_cast<char*>(&id), &node, device));
        ComPtr<IDXGIFactory4> factory;
        ComPtr<IDXGIAdapter1> adapter;
        CHECK(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        CHECK(factory->EnumAdapterByLuid(id, IID_PPV_ARGS(&adapter)));
        CHECK(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&gpu)));
        if (gpu->GetNodeCount() != 1 || node != 1)
            throw std::runtime_error("Single-node adapter required");
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        heap.CreationNodeMask = heap.VisibleNodeMask = node;
        D3D12_RESOURCE_DESC desc{};
        desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        desc.Width = size;
        desc.Height = desc.DepthOrArraySize = desc.MipLevels = desc.SampleDesc.Count = 1;
        desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        CHECK(gpu->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
            D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buffer)));
        CHECK(gpu->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence)));
        SharedHandle data, signal;
        CHECK(gpu->CreateSharedHandle(buffer.Get(), nullptr, GENERIC_ALL, nullptr, &data.value));
        CHECK(gpu->CreateSharedHandle(fence.Get(), nullptr, GENERIC_ALL, nullptr, &signal.value));
        CUDA_EXTERNAL_MEMORY_HANDLE_DESC mem{};
        mem.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE;
        mem.handle.win32.handle = data.value;
        mem.size = gpu->GetResourceAllocationInfo(node, 1, &desc).SizeInBytes;
        mem.flags = CUDA_EXTERNAL_MEMORY_DEDICATED;
        CHECK(cuImportExternalMemory(&memory, &mem));
        CUDA_EXTERNAL_MEMORY_BUFFER_DESC view{};
        view.size = size;
        CHECK(cuExternalMemoryGetMappedBuffer(&ptr, memory, &view));
        CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sem{};
        sem.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE;
        sem.handle.win32.handle = signal.value;
        CHECK(cuImportExternalSemaphore(&semaphore, &sem));
        CHECK(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        CHECK(DStorageGetFactory(IID_PPV_ARGS(&storage)));
        CHECK(storage->OpenFile(path, IID_PPV_ARGS(&file)));
        CHECK(storage->CreateStatusArray(1, "read", IID_PPV_ARGS(&status)));
        DSTORAGE_QUEUE_DESC q{};
        q.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        q.Capacity = DSTORAGE_MIN_QUEUE_CAPACITY;
        q.Priority = DSTORAGE_PRIORITY_NORMAL;
        q.Device = gpu.Get();
        CHECK(storage->CreateQueue(&q, IID_PPV_ARGS(&queue)));
    }

    void read(UINT64 offset, UINT size, UINT64 sequence) {
        DSTORAGE_REQUEST request{};
        request.Options.SourceType = DSTORAGE_REQUEST_SOURCE_FILE;
        request.Options.DestinationType = DSTORAGE_REQUEST_DESTINATION_BUFFER;
        request.Source.File = {file.Get(), offset, size};
        request.Destination.Buffer = {buffer.Get(), 0, size};
        request.UncompressedSize = size;
        queue->EnqueueRequest(&request);
        queue->EnqueueStatus(status.Get(), 0);
        queue->EnqueueSignal(fence.Get(), sequence);
        queue->Submit();
        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wait{};
        wait.params.fence.value = sequence;
        CHECK(cuWaitExternalSemaphoresAsync(&semaphore, &wait, 1, stream));
        CHECK(cuStreamSynchronize(stream));
        CHECK(status->GetHResult(0));
    }
};

int wmain(int argc, wchar_t** argv) {
    try {
        if (argc != 7) throw std::runtime_error("Expected file, ordinal, offset, size, rounds, measure");
        const int ordinal = std::stoi(argv[2]);
        const UINT64 offset = std::stoull(argv[3]);
        const UINT64 bytes = std::stoull(argv[4]);
        const int rounds = std::stoi(argv[5]);
        const bool measure = std::stoi(argv[6]) != 0;
        const auto length = std::filesystem::file_size(argv[1]);
        if (!bytes || bytes > (32u << 20) || bytes % 4096 || offset % 4096 || offset > length ||
            bytes > length - offset || rounds < 1 || rounds > 100)
            throw std::runtime_error("Invalid aligned range or repeat count");
        const UINT size = static_cast<UINT>(bytes);
        CHECK(cuInit(0));
        CUdevice device;
        CUcontext context;
        CHECK(cuDeviceGet(&device, ordinal));
        CHECK(cuDevicePrimaryCtxRetain(&context, device));
        CHECK(cuCtxSetCurrent(context));
        {
            Probe probe;
            try {
                probe.open(device, argv[1], size);
            } catch (const std::exception& e) {
                fprintf(stderr, "%s\n", e.what());
                return 2;
            }
            std::vector<unsigned char> expected(size), actual(size);
            std::ifstream input(std::filesystem::path(argv[1]), std::ios::binary);
            input.exceptions(std::ios::badbit | std::ios::failbit);
            double elapsed = 0;
            for (int i = 0; i < rounds; ++i) {
                const auto pos = offset + (i % ((length - offset) / size)) * bytes;
                const auto start = measure ? Clock::now() : Clock::time_point{};
                probe.read(pos, size, i + 1);
                if (measure) elapsed += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                CHECK(cuMemcpyDtoH(actual.data(), probe.ptr, size));
                input.seekg(pos);
                input.read(reinterpret_cast<char*>(expected.data()), size);
                if (actual != expected) throw std::runtime_error("CUDA payload mismatch");
            }
            printf("{\"verified_bytes\":%llu,\"explicit_staging_copies\":0,\"validation_d2h_copies\":%d,"
                   "\"fence_value\":%d,\"read_wait_ms\":", bytes * rounds, rounds, rounds);
            if (measure) printf("%.6f", elapsed);
            else printf("null");
            puts("}");
        }
        CHECK(cuDevicePrimaryCtxRelease(device));
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
