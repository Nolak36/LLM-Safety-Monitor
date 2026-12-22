"""Windows host counters and NVIDIA device 0. Poll once per second from one thread."""
import ctypes as C
import os


_GIB = 1 << 30
_UINT = C.c_uint32
_U64 = C.c_uint64
_HANDLE = C.c_void_p


class _MemoryStatus(C.Structure):
    _fields_ = [('length', _UINT), ('load', _UINT), ('total', _U64),
                ('available', _U64), ('page_total', _U64), ('page_avail', _U64),
                ('virtual_total', _U64), ('virtual_avail', _U64), ('extended', _U64)]


class _DeviceMemory(C.Structure):
    _fields_ = [('total', _U64), ('free', _U64), ('used', _U64)]


class _Utilization(C.Structure):
    _fields_ = [('gpu', _UINT), ('memory', _UINT)]


def _bind(lib, names, *args):
    for name in names.split():
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes, fn.restype = list(args), C.c_int
            return fn
    return None


def _cpu_percent(previous, current):
    if previous is None or current is None:
        return None
    idle, kernel, user = (b - a for a, b in zip(previous, current))
    # GetSystemTimes includes the idle interval in the kernel count.
    total = kernel + user
    if total <= 0 or min(idle, kernel, user) < 0 or idle > total:
        return None
    return 100.0 * (total - idle) / total


def _load_nvml():
    # Restrict DLL resolution to the system driver or the legacy NVIDIA directory.
    try:
        return C.CDLL('nvml.dll', winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    except OSError:
        for key in ('ProgramW6432', 'ProgramFiles'):
            if os.environ.get(key):
                path = os.path.join(os.environ[key], 'NVIDIA Corporation', 'NVSMI', 'nvml.dll')
                try:
                    return C.CDLL(path)
                except OSError:
                    pass
    return None


class Resources:
    """Device-wide usage. No CUDA context, background timers or child processes."""
    def __init__(self):
        self._times = self._memory = self._previous = None
        self._gpu = self._vram = self._shutdown = None
        self._device = _HANDLE()
        self._name = ''
        if os.name != 'nt':
            return
        try:
            kernel = C.WinDLL('kernel32.dll', winmode=0x800)
            self._times = _bind(kernel, 'GetSystemTimes', *([C.POINTER(_U64)] * 3))
            self._memory = _bind(kernel, 'GlobalMemoryStatusEx', C.POINTER(_MemoryStatus))
            self._previous = self._read_times()
        except OSError:
            pass
        try:
            self._open_gpu(_load_nvml())
        except OSError:
            self.close()

    def _open_gpu(self, lib):
        if lib is None:
            return
        init = _bind(lib, 'nvmlInit_v2 nvmlInit')
        shutdown = _bind(lib, 'nvmlShutdown')
        device = _bind(lib, 'nvmlDeviceGetHandleByIndex_v2 nvmlDeviceGetHandleByIndex',
                       _UINT, C.POINTER(_HANDLE))
        if not (init and shutdown and device) or init() != 0:
            return
        self._shutdown = shutdown
        if device(0, C.byref(self._device)) != 0 or not self._device.value:
            self.close()
            return
        self._gpu = _bind(lib, 'nvmlDeviceGetUtilizationRates', _HANDLE, C.POINTER(_Utilization))
        self._vram = _bind(lib, 'nvmlDeviceGetMemoryInfo', _HANDLE, C.POINTER(_DeviceMemory))
        read_name = _bind(lib, 'nvmlDeviceGetName', _HANDLE, C.POINTER(C.c_char), _UINT)
        buf = C.create_string_buffer(128)
        if read_name and read_name(self._device, buf, len(buf)) == 0:
            self._name = buf.value.decode('utf-8', 'replace').strip()

    def _read_times(self):
        idle, kernel, user = _U64(), _U64(), _U64()
        if self._times and self._times(C.byref(idle), C.byref(kernel), C.byref(user)):
            return idle.value, kernel.value, user.value
        return None

    def sample(self):
        """Percentages and GiB. A zero-length first CPU interval returns None."""
        data = dict(cpu=None, ram=None, ram_total=None, gpu=None, vram=None,
                    vram_total=None, name=self._name)
        try:
            now = self._read_times()
            data['cpu'] = _cpu_percent(self._previous, now)
            self._previous = now
        except OSError:
            self._previous = None
        mem = _MemoryStatus()
        mem.length = C.sizeof(mem)
        try:
            if self._memory and self._memory(C.byref(mem)) and 0 < mem.total >= mem.available:
                data['ram'] = (mem.total - mem.available) / _GIB
                data['ram_total'] = mem.total / _GIB
        except OSError:
            pass
        util, vram = _Utilization(), _DeviceMemory()
        try:
            if self._gpu and self._gpu(self._device, C.byref(util)) == 0 and util.gpu <= 100:
                data['gpu'] = float(util.gpu)
        except OSError:
            pass
        try:
            if self._vram and self._vram(self._device, C.byref(vram)) == 0 and 0 < vram.total >= vram.used:
                data['vram'] = vram.used / _GIB
                data['vram_total'] = vram.total / _GIB
        except OSError:
            pass
        return data

    def close(self):
        shutdown, self._shutdown = self._shutdown, None
        self._gpu = self._vram = None
        self._name = ''
        if shutdown:
            try:
                shutdown()
            except OSError:
                pass
