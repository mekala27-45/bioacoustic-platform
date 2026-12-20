// One real input channel. Precompute twiddles and permutation once per recording.
export function spectrum(n) {
  const reverse = new Uint16Array(n), window = new Float64Array(n);
  const cos = new Float64Array(n), sin = new Float64Array(n);
  const real = new Float64Array(n), imag = new Float64Array(n);
  const powers = new Float64Array(n / 2 + 1);
  for (let i = 0; i < n; i++) {
    reverse[i] = (reverse[i >> 1] >> 1) | ((i & 1) * n / 2);
    cos[i] = Math.cos(2 * Math.PI * i / n);
    sin[i] = -Math.sin(2 * Math.PI * i / n);
    window[i] = .5 - .5 * cos[i];
  }
  return (samples, center) => {
    for (let i = 0; i < n; i++)
      real[reverse[i]] = (samples[center - n/2 + i] ?? 0) * window[i];
    imag.fill(0);
    for (let half = 1; half < n; half *= 2) {
      for (let block = 0; block < n; block += 2 * half) {
        for (let j = 0; j < half; j++) {
          const a = block + j, b = a + half, k = j * n / (2 * half);
          const re = cos[k]*real[b] - sin[k]*imag[b];
          const im = sin[k]*real[b] + cos[k]*imag[b];
          real[b] = real[a] - re;
          imag[b] = imag[a] - im;
          real[a] += re;
          imag[a] += im;
        }
      }
    }
    // A unit-amplitude bin-centered sinusoid has unit peak power away from DC/Nyquist.
    for (let k = 0; k < powers.length; k++)
      powers[k] = (real[k]**2 + imag[k]**2) * (k === 0 || k === n/2 ? 4 : 16) / n**2;
    return powers;
  };
}

export function segment(db, open, close, maxGap, minimum) {
  const spans = [];
  let start = -1, end = -1;
  function flush() {
    if (start !== -1 && end - start >= minimum) spans.push({start, end});
    start = -1;
  }
  for (let i = 0; i < db.length; i++) {
    if (start === -1) {
      if (db[i] >= open) { start = i; end = i + 1; }
    } else if (db[i] > close) {
      end = i + 1;
    } else if (i + 1 - end > maxGap) {
      flush();
    }
  }
  flush();
  return spans;
}

export function analyze({channels, length, rate}) {
  const n = rate > 24000 ? 1024 : 512, bins = n/2 + 1;
  const hop = Math.round(rate / 100), frames = Math.ceil(length / hop);
  const pixels = new Uint8Array(frames * bins), db = new Float32Array(frames);
  const transform = spectrum(n), peak = new Float64Array(bins);
  for (let f = 0; f < frames; f++) {
    const center = Math.min(length - 1, f * hop + (hop >> 1));
    peak.fill(0);
    for (const channel of channels) {
      const p = transform(channel, center);
      for (let k = 0; k < bins; k++) peak[k] = Math.max(peak[k], p[k]);
    }
    let power = 0;
    for (let k = 0; k < bins; k++) {
      const hz = k * rate / n;
      if (hz >= 500 && hz <= 7500) power += peak[k];
      const level = 10 * Math.log10(peak[k] + 1e-12);
      pixels[f*bins+k] = Math.min(255, Math.max(0, Math.round((level + 90) * 255 / 90)));
    }
    db[f] = 10 * Math.log10(power + 1e-12);
  }
  const floor = db.slice().sort()[Math.floor(.2 * frames)];
  const open = Math.max(-65, floor + 9);
  const events = segment(db, open, open - 4, 5, 6).map(({start, end}) =>
    ({start: start * hop, end: Math.min(length, end * hop)}));
  return {events, pixels, db, bins, frames, hop, open, floor};
}
