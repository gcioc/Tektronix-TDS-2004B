import numpy as np
import pyvisa
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time
import threading
from collections import deque

class TektronixTDS2004B:
    """Class to control and visualize Tektronix TDS 2004B oscilloscope"""
    
    def __init__(self, resource_name=None):
        """
        Initialize connection to oscilloscope
        
        Parameters:
        -----------
        resource_name : str, optional
            VISA resource name (e.g., 'USB0::0x0699::0x0368::C000000::INSTR')
            If None, will try to find the oscilloscope automatically
        """
        self.rm = pyvisa.ResourceManager()
        
        if resource_name is None:
            # Try to find the oscilloscope automatically
            resources = self.rm.list_resources()
            print("Available resources:", resources)
            
            for resource in resources:
                try:
                    inst = self.rm.open_resource(resource)
                    idn = inst.query('*IDN?')
                    if 'TEKTRONIX' in idn.upper() and 'TDS' in idn.upper():
                        self.scope = inst
                        print(f"Connected to: {idn.strip()}")
                        break
                    inst.close()
                except:
                    continue
            else:
                raise ConnectionError("Could not find Tektronix TDS oscilloscope")
        else:
            self.scope = self.rm.open_resource(resource_name)
            print(f"Connected to: {self.scope.query('*IDN?').strip()}")
        
        # Configure communication
        self.scope.timeout = 1000
        self.scope.chunk_size = 20480
        self.scope.write('DATA:ENCDG RIBINARY')
        self.scope.write('DATA:WIDTH 1')
        self.scope.write('DATA:START 1')
        self.scope.write('DATA:STOP 2500')
        self.scope.write('HEADER OFF')
        
    def get_waveform(self, channel=1):
        """
        Read waveform data from specified channel
        
        Parameters:
        -----------
        channel : int
            Channel number (1-4)
            
        Returns:
        --------
        time : np.array
            Time values
        voltage : np.array
            Voltage values
        """
        # Set data source
        self.scope.write(f'DATA:SOURCE CH{channel}')
        
        # Get waveform preamble info
        x_incr = float(self.scope.query('WFMPRE:XINCR?'))
        x_zero = float(self.scope.query('WFMPRE:XZERO?'))
        pt_off = float(self.scope.query('WFMPRE:PT_OFF?'))
        y_mult = float(self.scope.query('WFMPRE:YMULT?'))
        y_zero = float(self.scope.query('WFMPRE:YZERO?'))
        y_off = float(self.scope.query('WFMPRE:YOFF?'))
        
        # Get the waveform data
        self.scope.write('CURVE?')
        raw_data = self.scope.read_raw()
        
        # Parse binary data (skip header)
        # Format: #<N><length><data>
        header_len = 2 + int(chr(raw_data[1]))
        data = np.frombuffer(raw_data[header_len:-1], dtype=np.int8)
        
        # Convert to voltage
        voltage = (data - y_off) * y_mult + y_zero
        
        # Create time array with proper offset
        time = ((np.arange(len(voltage)) - pt_off) * x_incr) + x_zero
        
        return time, voltage
    
    def get_waveform_fast(self, channel=1):
        """
        Faster waveform reading - uses cached parameters
        Call this after get_waveform() has been called once
        """
        # Use cached parameters if available
        if not hasattr(self, '_cached_params'):
            return self.get_waveform(channel)
        
        params = self._cached_params.get(channel)
        if params is None:
            return self.get_waveform(channel)
        
        # Set source and get curve in one operation (faster)
        self.scope.write(f'DATA:SOURCE CH{channel};:CURVE?')
        raw_data = self.scope.read_raw()
            
        header_len = 2 + int(chr(raw_data[1]))
        data = np.frombuffer(raw_data[header_len:-1], dtype=np.int8)
        
        voltage = (data - params['y_off']) * params['y_mult'] + params['y_zero']
        time = ((np.arange(len(voltage)) - params['pt_off']) * params['x_incr']) + params['x_zero']
        
        return time, voltage
    
    def get_waveform_fastest(self, channel=1):
        """
        Fastest waveform reading - assumes data source already set and parameters cached
        Use this in a loop where the channel doesn't change
        Must call setup_channel() once before using this
        """
        # Use cached parameters
        if not hasattr(self, '_cached_params'):
            raise RuntimeError("Must call cache_parameters() before using get_waveform_fastest()")
        
        params = self._cached_params.get(channel)
        if params is None:
            raise RuntimeError(f"No cached parameters for channel {channel}")
        
        # Only query curve data - no source change
        self.scope.write('CURVE?')
        raw_data = self.scope.read_raw()
            
        header_len = 2 + int(chr(raw_data[1]))
        data = np.frombuffer(raw_data[header_len:-1], dtype=np.int8)
        
        voltage = (data - params['y_off']) * params['y_mult'] + params['y_zero']
        time = ((np.arange(len(voltage)) - params['pt_off']) * params['x_incr']) + params['x_zero']
        
        return time, voltage
    
    def setup_channel(self, channel=1):
        """
        Setup channel for fastest repeated acquisition
        Call this once before using get_waveform_fastest() in a loop
        """
        self.scope.write(f'DATA:SOURCE CH{channel}')
        if not hasattr(self, '_cached_params') or channel not in self._cached_params:
            self.cache_parameters(channel)
    
    def cache_parameters(self, channel=1):
        """Cache waveform parameters for faster subsequent reads"""
        if not hasattr(self, '_cached_params'):
            self._cached_params = {}
        
        self.scope.write(f'DATA:SOURCE CH{channel}')
        
        self._cached_params[channel] = {
            'x_incr': float(self.scope.query('WFMPRE:XINCR?')),
            'x_zero': float(self.scope.query('WFMPRE:XZERO?')),
            'pt_off': float(self.scope.query('WFMPRE:PT_OFF?')),
            'y_mult': float(self.scope.query('WFMPRE:YMULT?')),
            'y_zero': float(self.scope.query('WFMPRE:YZERO?')),
            'y_off': float(self.scope.query('WFMPRE:YOFF?'))
        }
    
    def get_vertical_scale(self, channel=1):
        """Get vertical scale (V/div) for a channel"""
        return float(self.scope.query(f'CH{channel}:SCALE?'))
    
    def get_horizontal_scale(self):
        """Get horizontal scale (s/div)"""
        return float(self.scope.query('HORIZONTAL:MAIN:SCALE?'))
    
    def close(self):
        """Close connection to oscilloscope"""
        self.scope.close()
        self.rm.close()


class LiveOscilloscopeViewer:
    """Live visualization of oscilloscope data with threaded acquisition"""
    
    def __init__(self, scope, channels=[1], update_interval=16):
        """
        Initialize live viewer
        
        Parameters:
        -----------
        scope : TektronixTDS2004B
            Connected oscilloscope instance
        channels : list
            List of channels to display (e.g., [1, 2])
        update_interval : int
            Update interval in milliseconds
        """
        self.scope = scope
        self.channels = channels
        self.update_interval = update_interval
        self.frame_count = 0
        
        # Data buffer - stores latest waveform for each channel
        self.data_buffer = {}
        self.data_lock = threading.Lock()
        self.visa_lock = threading.Lock()  # Prevent simultaneous VISA access
        self.running = True
        self.recache_requested = False
        self.manual_rescale_requested = False
        
        # Cache parameters for faster reads
        print("Caching oscilloscope parameters...")
        for ch in channels:
            self.scope.cache_parameters(ch)
        
        # Setup plot with optimizations
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.fig.canvas.manager.set_window_title('Tektronix TDS 2004B - Live View')
        
        self.lines = []
        self.colors = ['blue', 'red', 'green', 'orange']
        
        for i, ch in enumerate(channels):
            line, = self.ax.plot([], [], label=f'CH{ch}', 
                                color=self.colors[i % len(self.colors)], 
                                linewidth=1.2, antialiased=True)
            self.lines.append(line)
        
        self.ax.set_xlabel('Time (s)', fontsize=12)
        self.ax.set_ylabel('Voltage (V)', fontsize=12)
        self.ax.set_title('Tektronix TDS 2004B - Live View', fontsize=14, fontweight='bold')
        self.ax.grid(True, alpha=0.3)
        self.ax.legend(loc='upper right')
        
        # Add rescale button
        from matplotlib.widgets import Button
        ax_button = self.fig.add_axes([0.85, 0.92, 0.1, 0.04])  # [left, bottom, width, height]
        self.rescale_button = Button(ax_button, 'Rescale Axes', 
                                      color='lightblue', hovercolor='skyblue')
        self.rescale_button.on_clicked(self.on_rescale_button_clicked)
        
        # Cache for axis limits
        self.axis_limits_set = False
        
        # Performance tracking
        self.last_update_time = time.time()
        self.fps_buffer = deque(maxlen=30)
    
    def on_rescale_button_clicked(self, event):
        """Callback when rescale button is clicked"""
        self.manual_rescale_requested = True
        self.recache_requested = True
    
    def acquisition_thread(self):
        """Background thread for continuous data acquisition"""
        while self.running:
            try:
                # Check if parameter recaching is requested
                if self.recache_requested:
                    with self.visa_lock:
                        for ch in self.channels:
                            self.scope.cache_parameters(ch)
                    self.recache_requested = False
                
                # Acquire waveform data
                for ch in self.channels:
                    with self.visa_lock:
                        time_data, voltage_data = self.scope.get_waveform_fast(ch)
                    
                    with self.data_lock:
                        self.data_buffer[ch] = (time_data, voltage_data)
                        
            except Exception as e:
                print(f"Acquisition error: {e}")
                time.sleep(0.01)
        
    def update(self, frame):
        """Update function for animation - uses buffered data"""
        try:
            should_rescale = False
            channels_with_data = 0
            
            with self.data_lock:
                for i, ch in enumerate(self.channels):
                    if ch in self.data_buffer:
                        time_data, voltage_data = self.data_buffer[ch]
                        self.lines[i].set_data(time_data, voltage_data)
                        channels_with_data += 1
                        
                # Initial axis setup - wait for all channels to have data
                if not self.axis_limits_set and channels_with_data == len(self.channels):
                    should_rescale = True
                    self.axis_limits_set = True
                    for ch in self.channels:
                        if ch in self.data_buffer:
                            time_data, voltage_data = self.data_buffer[ch]
                            print(f"CH{ch}: {len(voltage_data)} points, "
                                  f"V range: [{voltage_data.min():.3f}, {voltage_data.max():.3f}], "
                                  f"T range: [{time_data.min():.6f}, {time_data.max():.6f}]")
            
            # Check if manual rescale was requested
            if self.manual_rescale_requested:
                should_rescale = True
                self.manual_rescale_requested = False
            
            # Rescale axes when needed
            if should_rescale:
                self.ax.relim()
                self.ax.autoscale_view(True, True, True)
            
            # Calculate actual FPS
            current_time = time.time()
            if self.frame_count > 0:
                fps = 1.0 / (current_time - self.last_update_time)
                self.fps_buffer.append(fps)
                
                if self.frame_count == 30:
                    avg_fps = sum(self.fps_buffer) / len(self.fps_buffer)
                    print(f"Average update rate: {avg_fps:.1f} FPS")
            
            self.last_update_time = current_time
            self.frame_count += 1
            
        except Exception as e:
            print(f"Error updating plot: {e}")
            import traceback
            traceback.print_exc()
        
        return self.lines
    
    def start(self):
        """Start live visualization with background acquisition"""
        # Start acquisition thread
        self.acq_thread = threading.Thread(target=self.acquisition_thread, daemon=True)
        self.acq_thread.start()
        print("Background acquisition thread started")
        
        # Start animation
        self.ani = FuncAnimation(self.fig, self.update, 
                                interval=self.update_interval,
                                blit=True, cache_frame_data=False)
        plt.tight_layout()
        
        try:
            plt.show(block=True)
        finally:
            self.running = False
            if self.acq_thread.is_alive():
                self.acq_thread.join(timeout=1.0)
    
    def stop(self):
        """Stop live visualization"""
        self.running = False
        self.ani.event_source.stop()
        plt.close(self.fig)


def live_view(resource_name=None, channels=[1], update_interval=16):
    """
    Convenience function to start live oscilloscope visualization
    
    Parameters:
    -----------
    resource_name : str, optional
        VISA resource name. If None, auto-detect oscilloscope
    channels : list
        List of channels to display (e.g., [1, 2])
    update_interval : int
        Update interval in milliseconds
        
    Example:
    --------
    # View channel 1
    live_view(channels=[1])
    
    # View channels 1 and 2
    live_view(channels=[1, 2])
    
    # Specify resource and faster update
    live_view(resource_name='USB0::0x0699::0x0368::C000000::INSTR', 
              channels=[1], update_interval=50)
    """
    try:
        # Connect to oscilloscope
        scope = TektronixTDS2004B(resource_name)
        
        # Create and start viewer
        viewer = LiveOscilloscopeViewer(scope, channels, update_interval)
        print(f"\nStarting live view of channel(s): {channels}")
        print("Click 'Rescale Axes' button to update view when you change oscilloscope settings")
        print("Close the plot window to stop acquisition\n")
        
        viewer.start()
        
    except KeyboardInterrupt:
        print("\nStopping acquisition")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        try:
            scope.close()
            print("Connection closed")
        except:
            pass


if __name__ == "__main__":
    # Example usage
    print("Tektronix TDS 2004C Live Viewer")
    print("=" * 40)
    
    live_view(channels=[1, 2, 3, 4], update_interval=100)