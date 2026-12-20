import {test} from 'node:test';
import assert from 'node:assert/strict';
import {demo, encode, decode, random} from './audio.mjs';
import {analyze, segment, spectrum} from './spectrum.mjs';
import {Review, restore, csv, findCut} from './review.mjs';
import {match} from './score.mjs';

test('FFT agrees with a direct real DFT, including DC and Nyquist', () => {
  for (const n of [512,1024]) {
    const rng = random(n), x = Float32Array.from({length:n}, () => rng()-.5);
    const powers = spectrum(n)(x,n/2);
    for (let k = 0; k <= n/2; k++) {
      let real = 0, imag = 0;
      for (let i = 0; i < n; i++) {
        const theta = 2*Math.PI*i/n, y = x[i]*(.5-.5*Math.cos(theta));
        real += y*Math.cos(k*theta);
        imag -= y*Math.sin(k*theta);
      }
      const scale = (k && k !== n/2 ? 4 : 2) / n;
      assert.ok(Math.abs(powers[k] - (real**2 + imag**2)*scale**2) < 1e-12);
    }
  }
});

test('partial final frame, right-only signal and opposite phase survive analysis', () => {
  for (const rate of [8000, 11025, 44100, 48000]) {
    const x = new Float32Array(rate + 31);
    for (let i = Math.floor(.76*rate); i < x.length; i++) x[i] = .4*Math.sin(i*2*Math.PI*1000/rate);
    for (const left of [new Float32Array(x.length), x.map(v=>-v)]) {
      const audio = decode(encode({channels:[left,x],rate}));
      const {events,pixels,db} = analyze(audio);
      assert.ok(db.every(Number.isFinite));
      assert.ok(pixels.some(k => k >= 210));
      assert.equal(events.length,1);
      assert.equal(events[0].end,x.length);
      const encoded = encode(audio,events[0].start,events[0].end);
      const clip = decode(encoded);
      assert.equal(clip.length,x.length-events[0].start);
      for (let i=0;i<2;i++)
        assert.deepEqual(clip.channels[i],audio.channels[i].slice(events[0].start));
    }
  }
});

test('silence and the final single PCM sample', () => {
  const x = new Float32Array(16001);
  assert.deepEqual(analyze(decode(encode({channels:[x],rate:16000}))).events,[]);
  x[16000] = -1;
  const one = decode(encode({channels:[x],rate:16000},16000,16001));
  assert.equal(one.channels[0][0],-1);
  assert.equal(analyze(one).frames,1);
});

test('skip padded metadata and reject truncation, invalid format, alignment and excessive duration', () => {
  const wav = demo();
  assert.throws(() => decode(wav.slice(0,-1)));
  for (const [i,v] of [[20,3],[22,3],[32,3],[34,24],[40,65000]]) {
    const copy = wav.slice(0);
    new DataView(copy).setUint16(i,v,true);
    assert.throws(() => decode(copy));
  }
  const padded = new Uint8Array(wav.byteLength+10);
  padded.set(new Uint8Array(wav,0,12));
  padded.set([74,85,78,75,1,0,0,0,42,0],12);
  padded.set(new Uint8Array(wav,12),22);
  new DataView(padded.buffer).setUint32(4,padded.length-8,true);
  assert.deepEqual(decode(padded.buffer),decode(wav));
  assert.throws(() => decode(encode({rate:8000,channels:[new Float32Array(480001)]})));
});

test('segmenter bridges exactly two quiet frames and trims trailing quiet', () => {
  assert.deepEqual(segment([-30,-5,-25,-25,-15,-25,-25],-10,-20,2,2),[{start:1,end:5}]);
  assert.deepEqual(segment([-15,-10,-20,-10,-15],-10,-20,0,2),[{start:3,end:5}]);
  assert.deepEqual(segment([1,1,0,0,0,1,1],1,0,2,2),[{start:0,end:2},{start:5,end:7}]);
});

test('augmenting path rescues a second match at exactly half overlap', () => {
  const p = [{start:0,end:12},{start:0,end:6}], t = [{start:0,end:9},{start:6,end:12}];
  assert.deepEqual(match(p,t),[{prediction:1,truth:0},{prediction:0,truth:1}]);
  assert.equal(match([p[0],p[0]],[t[1]]).length,1);
  assert.equal(match([p[1]],[t[1]]).length,0);
});

const event = {start:0,end:101,status:'kept',note:'two tones'};
test('split is atomic and undo returns the original selection and decision', () => {
  const r = new Review([event],101);
  assert.throws(()=>r.split(101));
  assert.equal(r.past.length,0);
  assert.equal(findCut(event,{hop:10,db:[0,0,3,3,1,4,5,3,3,0]}),45);
  r.split(45);
  assert.equal(r.current.start,45);
  assert.equal(r.events[0].end,45);
  assert.ok(r.events.every(e=>e.status==='pending'));
  r.move(false);
  assert.deepEqual(r.events,[event]);
  assert.equal(r.current,event);
  r.move(true);
  assert.equal(r.current.end,101);
  r.move(false);
  r.revise({note:'corrected'});
  assert.equal(r.future.length,0);
});

test('save and resume requires identical source and valid full set of bounds', () => {
  const data = {version:1,sha256:'abc',events:[event]};
  assert.deepEqual(restore(JSON.stringify(data),'abc',101),[event]);
  assert.throws(()=>restore(JSON.stringify(data),'xyz',101));
  for (const change of [{end:0},{end:102},{start:-1},{start:1.2},{status:'x'},{note:null}])
    assert.throws(()=>restore(JSON.stringify({...data,events:[event,{...event,...change}]}),'abc',101));
});

test('CSV excludes unapproved regions and quotes formula-like notes', () => {
  const out = csv([{...event,note:' =sum("hi",1)'},{...event,status:'skipped'}],8000);
  assert.equal(out.split('\r\n').length,3);
  assert.ok(out.includes('"\' =sum(""hi"",1)"'));
  assert.ok(!out.includes('two tones'));
});

test('demo has nine separate regions and a portable PCM round trip', () => {
  const bytes = demo();
  assert.deepEqual(encode(decode(bytes)),bytes);
  assert.equal(analyze(decode(bytes)).events.length,9);
});
