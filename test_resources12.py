"""Monitor tests using fake Win32 and NVML calls, without loading a model."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch
import resources12 as r


def fake_kernel():
    clocks = iter([(100, 200, 150), (125, 240, 210)])

    def times(*pointers):
        row = next(clocks, None)
        if row is None:
            return 0
        for dest, value in zip(pointers, row):
            dest._obj.value = value
        return 1

    def ram(dest):
        mem = dest._obj
        if mem.length != 64:
            return 0
        mem.total, mem.available = 32 << 30, 14 << 30
        return 1

    return SimpleNamespace(GetSystemTimes=Mock(side_effect=times),
                           GlobalMemoryStatusEx=Mock(side_effect=ram))


def fake_driver():
    def get_handle(index, out):
        out._obj.value = 42
        return 0

    def get_name(device, out, size):
        out.value = b'NVIDIA test device'
        return 0

    def gpu(device, out):
        out._obj.gpu = 33
        return 0

    def vram(device, out):
        out._obj.total, out._obj.used = 24 << 30, 9 << 29
        return 0

    return SimpleNamespace(nvmlInit_v2=Mock(return_value=0), nvmlShutdown=Mock(return_value=0),
                           nvmlDeviceGetHandleByIndex_v2=Mock(side_effect=get_handle),
                           nvmlDeviceGetName=Mock(side_effect=get_name),
                           nvmlDeviceGetUtilizationRates=Mock(side_effect=gpu),
                           nvmlDeviceGetMemoryInfo=Mock(side_effect=vram))


class MonitorTests(TestCase):
    def monitor(self, driver):
        with patch.object(r, 'os', SimpleNamespace(name='nt')), \
             patch.object(r.C, 'WinDLL', create=True, return_value=fake_kernel()), \
             patch.object(r, '_load_nvml', return_value=driver):
            monitor = r.Resources()
        self.addCleanup(monitor.close)
        return monitor

    def test_cpu_interval(self):
        self.assertIsNone(r._cpu_percent(None, (1, 2, 3)))
        self.assertIsNone(r._cpu_percent((1, 2, 3), (1, 2, 3)))
        self.assertIsNone(r._cpu_percent((2, 4, 5), (1, 5, 8)))
        self.assertEqual(r._cpu_percent((0, 0, 0), (50, 50, 0)), 0.0)
        self.assertEqual(r._cpu_percent((0, 0, 0), (0, 10, 40)), 100.0)

    def test_readings_and_lifecycle(self):
        driver = fake_driver()
        m = self.monitor(driver)
        self.assertEqual(m.sample(), dict(cpu=75., ram=18., ram_total=32., gpu=33.,
                                         vram=4.5, vram_total=24., name='NVIDIA test device'))
        self.assertIsNone(m.sample()['cpu'])
        driver.nvmlInit_v2.assert_called_once_with()
        driver.nvmlDeviceGetName.assert_called_once()
        m.close()
        m.close()
        driver.nvmlShutdown.assert_called_once_with()
        self.assertIsNone(m.sample()['gpu'])

    def test_host_without_nvml(self):
        self.assertEqual(self.monitor(None).sample(),
                         dict(cpu=75., ram=18., ram_total=32., gpu=None,
                              vram=None, vram_total=None, name=''))

    def test_no_device(self):
        driver = fake_driver()
        driver.nvmlDeviceGetHandleByIndex_v2 = Mock(return_value=6)
        m = self.monitor(driver)
        self.assertIsNone(m.sample()['gpu'])
        driver.nvmlDeviceGetMemoryInfo.assert_not_called()
        m.close()
        driver.nvmlShutdown.assert_called_once_with()

    def test_failed_init(self):
        driver = fake_driver()
        driver.nvmlInit_v2.return_value = 9
        m = self.monitor(driver)
        self.assertIsNone(m.sample()['vram'])
        m.close()
        driver.nvmlShutdown.assert_not_called()

    def test_unsupported_metrics_are_independent(self):
        driver = fake_driver()
        del driver.nvmlDeviceGetName
        driver.nvmlDeviceGetUtilizationRates = Mock(return_value=3)
        m = self.monitor(driver)
        sample = m.sample()
        self.assertEqual(sample['name'], '')
        self.assertIsNone(sample['gpu'])
        self.assertEqual(sample['vram'], 4.5)
        driver.nvmlDeviceGetMemoryInfo.side_effect = OSError
        self.assertIsNone(m.sample()['vram'])


if __name__ == '__main__':
    main()
