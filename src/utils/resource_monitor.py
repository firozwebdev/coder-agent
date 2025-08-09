"""Resource monitoring utilities."""

import psutil
import time
import threading
from typing import Dict, Optional, Callable
from dataclasses import dataclass

from .logging import get_logger

logger = get_logger(__name__)


@dataclass
class ResourceUsage:
    """Resource usage information."""
    ram_used_gb: float
    ram_percent: float
    cpu_percent: float
    vram_used_gb: Optional[float] = None
    vram_percent: Optional[float] = None


class ResourceMonitor:
    """Monitor system resources and trigger callbacks when thresholds are exceeded."""
    
    def __init__(self):
        self.peak_ram = 0.0
        self.peak_vram = 0.0
        self.peak_cpu = 0.0
        self.is_monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.callbacks: Dict[str, Callable[[ResourceUsage], None]] = {}
        
    def add_callback(self, name: str, callback: Callable[[ResourceUsage], None]) -> None:
        """Add a callback to be triggered when resources are checked."""
        self.callbacks[name] = callback
        
    def remove_callback(self, name: str) -> None:
        """Remove a callback."""
        if name in self.callbacks:
            del self.callbacks[name]
    
    def get_gpu_memory(self) -> Optional[Dict[str, float]]:
        """Get GPU memory usage. Returns None if no GPU or error."""
        try:
            import GPUtil
            gpus = GPUtil.getGPUs()
            if gpus:
                gpu = gpus[0]  # Use first GPU
                return {
                    'used_gb': gpu.memoryUsed / 1024,
                    'total_gb': gpu.memoryTotal / 1024,
                    'percent': (gpu.memoryUsed / gpu.memoryTotal) * 100
                }
        except ImportError:
            # GPUtil not available, try nvidia-ml-py
            try:
                import pynvml
                pynvml.nvmlInit()
                handle = pynvml.nvmlDeviceGetHandleByIndex(0)
                info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                return {
                    'used_gb': info.used / (1024**3),
                    'total_gb': info.total / (1024**3),
                    'percent': (info.used / info.total) * 100
                }
            except (ImportError, Exception):
                pass
        except Exception as e:
            logger.warning(f"Could not get GPU memory: {e}")
        
        return None
    
    def get_current_usage(self) -> ResourceUsage:
        """Get current resource usage."""
        # RAM usage
        ram = psutil.virtual_memory()
        ram_used_gb = ram.used / (1024**3)
        ram_percent = ram.percent
        
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        
        # GPU usage
        gpu_info = self.get_gpu_memory()
        vram_used_gb = gpu_info['used_gb'] if gpu_info else None
        vram_percent = gpu_info['percent'] if gpu_info else None
        
        return ResourceUsage(
            ram_used_gb=ram_used_gb,
            ram_percent=ram_percent,
            cpu_percent=cpu_percent,
            vram_used_gb=vram_used_gb,
            vram_percent=vram_percent
        )
    
    def update_peaks(self, usage: ResourceUsage) -> None:
        """Update peak usage values."""
        self.peak_ram = max(self.peak_ram, usage.ram_used_gb)
        self.peak_cpu = max(self.peak_cpu, usage.cpu_percent)
        if usage.vram_used_gb:
            self.peak_vram = max(self.peak_vram, usage.vram_used_gb)
    
    def _monitor_loop(self, interval: float = 5.0) -> None:
        """Main monitoring loop."""
        while self.is_monitoring:
            try:
                usage = self.get_current_usage()
                self.update_peaks(usage)
                
                # Trigger callbacks
                for name, callback in self.callbacks.items():
                    try:
                        callback(usage)
                    except Exception as e:
                        logger.error(f"Error in callback {name}: {e}")
                
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(interval)
    
    def start_monitoring(self, interval: float = 5.0) -> None:
        """Start resource monitoring in a background thread."""
        if self.is_monitoring:
            logger.warning("Monitoring already started")
            return
        
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(
            target=self._monitor_loop,
            args=(interval,),
            daemon=True
        )
        self.monitor_thread.start()
        logger.info("Resource monitoring started")
    
    def stop_monitoring(self) -> None:
        """Stop resource monitoring."""
        if not self.is_monitoring:
            return
        
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=10)
        logger.info("Resource monitoring stopped")
    
    def get_stats(self) -> Dict[str, float]:
        """Get monitoring statistics."""
        current = self.get_current_usage()
        return {
            'current_ram_gb': current.ram_used_gb,
            'current_ram_percent': current.ram_percent,
            'current_cpu_percent': current.cpu_percent,
            'current_vram_gb': current.vram_used_gb or 0.0,
            'current_vram_percent': current.vram_percent or 0.0,
            'peak_ram_gb': self.peak_ram,
            'peak_cpu_percent': self.peak_cpu,
            'peak_vram_gb': self.peak_vram,
        }


# Global monitor instance
_monitor: Optional[ResourceMonitor] = None


def get_resource_monitor() -> ResourceMonitor:
    """Get the global resource monitor instance."""
    global _monitor
    if _monitor is None:
        _monitor = ResourceMonitor()
    return _monitor
