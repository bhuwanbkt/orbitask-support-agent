// AudioWorklet: forwards raw mono Float32 microphone frames to the main thread.
// The AudioContext runs at 24 kHz, so frames are already at the rate the Realtime API expects.
class PcmRecorder extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel && channel.length) {
      this.port.postMessage(channel.slice(0));
    }
    return true;
  }
}

registerProcessor("pcm-recorder", PcmRecorder);
