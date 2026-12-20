import {random, decode, encode} from './audio.mjs';
import {analyze} from './spectrum.mjs';
import {match} from './score.mjs';

const rate = 16000, tau = 2*Math.PI;

function fixture(group, seed) {
  const rng = random(seed), x = new Float32Array(rate*4 + 37), truth = [];
  const noise = {quiet:.012, noisy:.085, close:.032, background:.04}[group];
  for (let i = 0; i < x.length; i++)
    x[i] = noise*(2*rng()-1) + .04*Math.sin(tau*140*i/rate);
  if (group !== 'background') {
    let start = Math.floor(rate*(.1+.3*rng()));
    for (let k = 0; k < 4; k++) {
      const length = Math.floor(rate*(.18+.23*rng()));
      const freq = 850+2800*rng(), sweep = 1000*(rng()-.5);
      const level = .12+.28*rng();
      for (let i = 0; i < length; i++) {
        const u = i/length;
        x[start+i] += level*Math.min(1,u*9,(1-u)*9)*Math.sin(tau*(freq+sweep*u/2)*i/rate);
      }
      truth.push({start, end:start+length});
      const gap = group === 'close' && k === 1 ? .012+.08*rng() : .2+.22*rng();
      start += length + Math.floor(rate*gap);
    }
  } else if (seed % 4 === 0) {
    // A short burst of broadband interference is a negative in this exercise.
    for (let i = rate; i < rate+1800; i++) x[i] += .2*(2*rng()-1);
  }
  return {audio:decode(encode({channels:[x],rate})), truth};
}

function summarize(runs) {
  let tp = 0, fp = 0, fn = 0;
  const errors = [];
  for (const r of runs) {
    tp += r.matches.length;
    fp += r.predicted.length - r.matches.length;
    fn += r.truth.length - r.matches.length;
    for (const m of r.matches)
      errors.push(Math.abs(r.predicted[m.prediction].start-r.truth[m.truth].start)*1000/rate);
  }
  const ratio = (a,b) => b ? +(a/b).toFixed(4) : null;
  return {clips:runs.length, tp, fp, fn, precision:ratio(tp,tp+fp), recall:ratio(tp,tp+fn),
    f1:ratio(2*tp,2*tp+fp+fn), meanAbsoluteOnsetMs:ratio(errors.reduce((a,b)=>a+b,0),tp)};
}

const conditions = {}, runs = [];
for (const group of ['quiet','noisy','close','background']) {
  const samples = [];
  for (let i = 0; i < 16; i++) {
    const seed = 1800 + runs.length;
    const {audio, truth} = fixture(group,seed);
    const predicted = analyze(audio).events;
    const result = {group,seed,truth,predicted,matches:match(predicted,truth)};
    samples.push(result);
    runs.push(result);
  }
  conditions[group] = summarize(samples);
}
console.log(JSON.stringify({experiment:'Synthetic sweep detection, version 1',rate,
  units:'Half-open sample indices',rule:'Maximum one-to-one matches at temporal IoU >= 0.5',
  overall:summarize(runs),conditions,runs},null,2));
