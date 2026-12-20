// WAV boundaries are always per-channel sample indexes, including the start and excluding the end.
export const LIMIT = 12 * 1024 * 1024;

export function decode(bytes) {
  const dv = new DataView(bytes);
  const tag = i => String.fromCharCode(...new Uint8Array(bytes, i, 4));
  const u16 = i => dv.getUint16(i, true);
  const u32 = i => dv.getUint32(i, true);
  if (bytes.byteLength > LIMIT || bytes.byteLength < 44 || tag(0) !== 'RIFF' ||
      tag(8) !== 'WAVE' || u32(4) + 8 !== bytes.byteLength)
    throw Error('Expected a complete RIFF/WAVE file, up to 12 MiB.');
  let format, data, size;
  for (let p = 12; p < bytes.byteLength;) {
    if (p + 8 > bytes.byteLength) throw Error('Incomplete chunk header.');
    const name = tag(p), length = u32(p + 4);
    p += 8;
    if (p + length + length % 2 > bytes.byteLength) throw Error('Incomplete WAV chunk.');
    if (name === 'fmt ') {
      if (format || length < 16) throw Error('Malformed format chunk.');
      format = p;
    }
    if (name === 'data') {
      if (data) throw Error('Multiple audio chunks are unsupported.');
      data = p;
      size = length;
    }
    p += length + length % 2;
  }
  if (!format || !size) throw Error('Missing format or empty audio.');
  const rate = u32(format + 4), count = u16(format + 2);
  if (u16(format) !== 1 || u16(format + 14) !== 16 || ![1, 2].includes(count) ||
      rate < 8000 || rate > 48000)
    throw Error('Choose mono or stereo 16-bit PCM WAV at 8 to 48 kHz.');
  const step = count * 2, length = size / step;
  if (u32(format + 8) !== step * rate || u16(format + 12) !== step || size % step)
    throw Error('Broken PCM sample alignment.');
  if (length > rate * 60) throw Error('Trim the recording to 60 seconds or less.');
  const channels = Array.from({length: count}, () => new Float32Array(length));
  for (let i = 0; i < length; i++)
    for (const channel of channels) {
      channel[i] = dv.getInt16(data, true) / 32768;
      data += 2;
    }
  return {rate, length, channels};
}

export function encode({channels, rate}, start = 0, end = channels[0].length) {
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 ||
      end <= start || channels.some(c => end > c.length)) throw Error('Invalid clip bounds.');
  const step = 2 * channels.length, size = (end - start) * step;
  const dv = new DataView(new ArrayBuffer(44 + size));
  const tag = (i, s) => [...s].forEach((c, j) => dv.setUint8(i + j, c.charCodeAt(0)));
  const u16 = (i, n) => dv.setUint16(i, n, true);
  const u32 = (i, n) => dv.setUint32(i, n, true);
  tag(0, 'RIFF'); u32(4, size + 36); tag(8, 'WAVE'); tag(12, 'fmt ');
  u32(16, 16); u16(20, 1); u16(22, channels.length); u32(24, rate);
  u32(28, rate * step); u16(32, step); u16(34, 16); tag(36, 'data'); u32(40, size);
  let p = 44;
  for (let i = start; i < end; i++)
    for (const c of channels) {
      dv.setInt16(p, Math.max(-32768, Math.min(32767, Math.round(c[i] * 32768))), true);
      p += 2;
    }
  return dv.buffer;
}

export function random(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

// A repeatable listening exercise. No recorded field audio or labels.
export function demo() {
  const rate = 16000, x = new Float32Array(rate * 12);
  const rng = random(373), tau = 2 * Math.PI;
  let air = 0;
  for (let i = 0; i < x.length; i++) {
    const t = i / rate;
    air = .95 * air + (rng() - .5) * .018;
    x[i] = air * (.5 + .25 * Math.sin(2 * t)) + .012 * Math.sin(tau * 107 * t)
      + .009 * (rng() - .5) + .002 * Math.sin(tau * 4550 * t) * Math.sin(t * 45);
  }
  for (const [at, duration, f, sweep, bend, pulses] of [
    [.46,.79,1580,780,830,3], [1.72,.45,2900,-1600,220,1],
    [2.8,1.23,830,420,600,6], [4.44,.54,2300,-1100,580,2],
    [5.22,.57,1950,-700,750,2], [6.42,1.48,580,940,330,9],
    [8.52,.82,2730,-1450,-530,4], [9.74,.39,1640,1200,270,1],
    [10.61,1,1170,320,870,4]
  ]) {
    let phase = 0;
    for (let i = 0; i < rate * duration; i++) {
      const u = i / (rate * duration);
      const frequency = f + sweep*u + bend*Math.sin(Math.PI*u)
        + 95*Math.sin(tau*pulses*u) + 20*Math.sin(tau*33*u);
      phase += tau * frequency / rate;
      const amp = .32 * Math.sin(Math.PI*u)**.6 * (.58 - .42*Math.cos(tau*pulses*u));
      x[Math.round(at*rate) + i] += amp * (Math.sin(phase) + .32*Math.sin(2*phase)
        + (frequency < 2500 ? .09*Math.sin(3*phase) : 0) + .05*(rng() - .5));
    }
  }
  return encode({channels: [x], rate});
}
