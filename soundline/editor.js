const $ = id => document.getElementById(id);
const note = value => { $('message').textContent = value; };
const error = value => { $('error').textContent = value?.message || value || ''; };
const two = x => String(x).padStart(2, '0');
const clock = seconds => {
  const ms = Math.round(seconds * 1000);
  return two(Math.floor(ms / 60000)) + ':' + two(Math.floor(ms / 1000) % 60) + '.' +
    String(ms % 1000).padStart(3, '0');
};
const clamp = (n, low, high) => Math.max(low, Math.min(n, high));
let audio, analysis, review, digest, worker, heat, generation = 0, dirty = false;
let zoom = 1, offset = 0, drag, busy = false;
let ctx, source, buffer, playToken = 0, frame, loop = false;
const plot = $('plot'), rail = $('rail');
const width = () => Math.ceil(audio.length / zoom);
const scale = sample => 100 * (sample - offset) / width();
const number = e => two(review.events.indexOf(e) + 1);

function pointer(sample) {
  const percent = scale(sample);
  $('cursor').hidden = percent < 0 || percent > 100;
  $('cursor').style.left = percent + '%';
  $('clock').textContent = clock(sample / audio.rate);
}

function stop() {
  playToken++;
  cancelAnimationFrame(frame);
  if (source) {
    source.onended = null;
    source.stop();
    source.disconnect();
    source = null;
  }
  $('symbol').setAttribute('d', 'M6 3v18l15-9Z');
  $('play').setAttribute('aria-label', 'Play region');
  $('all').textContent = 'Play full';
  if (audio) pointer(review.current?.start ?? 0);
}

async function play(full) {
  if (busy || !audio) return;
  if (source) { stop(); return; }
  const {start, end} = full || !review.current ? {start:0, end:audio.length} : review.current;
  const token = ++playToken;
  try {
    ctx ??= new AudioContext();
    await ctx.resume();
    if (token !== playToken) return;
    if (!buffer) {
      buffer = ctx.createBuffer(audio.channels.length, audio.length, audio.rate);
      audio.channels.forEach((channel, i) => buffer.copyToChannel(channel, i));
    }
    const gain = ctx.createGain();
    gain.gain.value = .33;
    gain.connect(ctx.destination);
    source = ctx.createBufferSource();
    source.buffer = buffer;
    source.loop = loop;
    source.loopStart = start / audio.rate;
    source.loopEnd = end / audio.rate;
    source.connect(gain);
    source.onended = () => { if (token === playToken) stop(); };
    const began = ctx.currentTime;
    if (loop) source.start(0, start / audio.rate);
    else source.start(0, start / audio.rate, (end - start) / audio.rate);
    $('play').setAttribute('aria-label', 'Stop playback');
    $('symbol').setAttribute('d', 'M5 5h14v14H5Z');
    $('all').textContent = 'Stop';
    function tick() {
      if (token !== playToken) return;
      const elapsed = (ctx.currentTime - began) * audio.rate;
      pointer(start + (loop ? elapsed % (end-start) : Math.min(elapsed, end-start)));
      frame = requestAnimationFrame(tick);
    }
    tick();
  } catch (e) { stop(); error(e); }
}

function makeHeat({bins, frames, pixels}) {
  const sheet = document.createElement('canvas');
  sheet.width = frames;
  sheet.height = bins;
  const c = sheet.getContext('2d'), image = c.createImageData(frames, bins);
  const colors = [[11,10,25],[37,32,91],[130,61,147],[225,87,107],[255,158,82],[255,250,164]];
  const lut = Array.from({length:256}, (_, i) => {
    const t = i / 51, j = Math.min(4, Math.floor(t));
    return colors[j].map((v, k) => v + (colors[j+1][k]-v)*(t-j)).concat(255);
  });
  for (let x = 0; x < frames; x++)
    for (let y = 0; y < bins; y++)
      image.data.set(lut[pixels[x*bins+y]], 4*((bins-y-1)*frames+x));
  c.putImageData(image, 0, 0);
  return sheet;
}

function highlight(e = review.current, title = e ? number(e) : '') {
  const mark = $('mark');
  mark.hidden = !e || e.end <= offset || e.start >= offset + width();
  if (mark.hidden) return;
  mark.style.left = scale(e.start) + '%';
  mark.style.width = ((e.end-e.start)*100/width()) + '%';
  $('badge').textContent = title;
}

function draw() {
  if (!audio) return;
  const canvas = $('surface'), w = plot.clientWidth, h = plot.clientHeight;
  const dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.round(w*dpr);
  canvas.height = Math.round(h*dpr);
  const c = canvas.getContext('2d');
  c.scale(dpr, dpr);
  const split = Math.floor(h*.34), mid = (split + 27)/2;
  const samples = width(), dx = samples / w;
  c.drawImage(heat, offset/analysis.hop, 0, samples/analysis.hop, analysis.bins, 0, split, w, h-split);
  c.fillStyle = '#111620';
  c.fillRect(0,0,w,split);
  c.fillStyle = '#263640';
  c.fillRect(0,mid,w,1);
  const step = [.001,.002,.005,.01,.02,.05,.1,.2,.5,1,2,5,10,20,30,60]
    .find(s => s * audio.rate / dx >= 68) || 60;
  c.font = '11px Consolas, monospace';
  for (let i = Math.ceil(offset/audio.rate/step); i*step*audio.rate < offset+samples; i++) {
    const x = Math.round((i*step*audio.rate-offset)/dx);
    c.fillStyle = '#ffffff20';
    c.fillRect(x, 21, 1, h-21);
    c.fillStyle = '#c8d2e2';
    c.fillText((i*step).toFixed(step < .01 ? 3 : step < .1 ? 2 : 1)+'s',x+5,16);
  }
  for (const e of review.events) {
    if (e.end <= offset || e.start >= offset + samples) continue;
    c.fillStyle = {kept:'#60dacc', skipped:'#bc776c', pending:'#8995b3'}[e.status];
    c.fillRect((e.start-offset)/dx, 24, Math.max(1,(e.end-e.start)/dx), 3);
  }
  const amp = (split-32)*.48;
  c.fillStyle = '#63dfce';
  for (let x = 0; x < w; x++) {
    const first = offset + Math.floor(x*dx), last = offset + Math.ceil((x+1)*dx);
    let lo = 0, hi = 0;
    for (const channel of audio.channels)
      for (let i = first; i < Math.min(last,audio.length); i++) {
        lo = Math.min(lo,channel[i]);
        hi = Math.max(hi,channel[i]);
      }
    c.fillRect(x, mid-amp*Math.sqrt(hi), 1, Math.max(1,amp*(Math.sqrt(hi)+Math.sqrt(-lo))));
  }
  for (let i = 1; i < 5; i++) {
    const y = Math.round(h-(h-split)*i/5);
    c.fillStyle = '#ffffff26';
    c.fillRect(0,y,w,1);
    c.fillStyle = '#0b0a19c9';
    c.fillRect(0,y-8,62,16);
    c.fillStyle = '#ebeffc';
    c.fillText((audio.rate*i/10000).toFixed(1)+' kHz',5,y+4);
  }
  highlight();
  if (!source) pointer(review.current?.start ?? 0);
  $('fit').textContent = zoom + '×';
  $('pan').max = audio.length - samples;
  $('pan').value = offset;
  $('pan').disabled = zoom === 1 || busy;
  $('minus').disabled = zoom === 1;
  $('plus').disabled = zoom >= 64 || samples < 4;
}

function center() {
  if (zoom === 1) offset = 0;
  else if (review.current) {
    const e = review.current;
    offset = clamp(Math.floor((e.start + e.end - width()) / 2), 0, audio.length - width());
  } else offset = Math.min(offset,audio.length-width());
}

function render(message) {
  const e = review.current, events = review.events;
  const keep = events.filter(a => a.status === 'kept').length;
  const pending = events.filter(a => a.status === 'pending').length;
  $('count').textContent = two(events.length);
  $('progress').textContent = keep+' kept · '+(events.length-pending-keep)+' skipped · '+pending+' pending';
  const focused = rail.contains(document.activeElement);
  rail.replaceChildren();
  let active;
  events.forEach((entry,i) => {
    const b = document.createElement('button'), t = document.createElement('small');
    b.textContent = two(i+1);
    t.textContent = (entry.start/audio.rate).toFixed(2)+'s';
    b.append(t);
    b.className = entry.status;
    b.title = 'Event '+(i+1)+', '+entry.status+' at '+t.textContent+' '+entry.note;
    b.setAttribute('aria-label', b.title);
    b.setAttribute('aria-current', String(e === entry));
    b.onclick = () => select(entry);
    rail.append(b);
    if (e === entry) active = b;
  });
  if (active) {
    if (focused) active.focus({preventScroll:true});
    if (active.offsetLeft < rail.offsetLeft+rail.scrollLeft ||
        active.offsetLeft+active.offsetWidth > rail.offsetLeft+rail.scrollLeft+rail.clientWidth)
      rail.scrollLeft = active.offsetLeft-rail.offsetLeft-rail.clientWidth/2+active.offsetWidth/2;
  } else rail.textContent = 'No events detected. Add a region or drag across the recording.';
  $('which').textContent = e ? number(e)+' · '+e.status : 'No region';
  $('span').textContent = e ? ((e.end-e.start)/audio.rate).toFixed(3)+' s' : 'Full audio';
  for (const key of ['start','end']) {
    $(key).max = (audio.length/audio.rate).toFixed(6);
    $(key).value = e ? String(+(e[key]/audio.rate).toFixed(6)) : '';
  }
  $('note').value = e?.note ?? '';
  for (const key of ['start','end','note','keep','skip','clip','prev','next']) $(key).disabled = !e;
  $('export').disabled = !keep;
  $('split').disabled = !e || e.end-e.start < 2;
  $('undo').disabled = !review.past.length;
  $('redo').disabled = !review.future.length;
  $('save').textContent = dirty ? 'Save review *' : 'Save review';
  note(message || (e ? 'Event '+number(e)+', '+e.status+'. Drag across the plot to add a region.' : 'Use Play full to listen.'));
  center();
  draw();
}

function select(e) {
  if (!e || busy) return;
  stop();
  review.current = e;
  render();
}
function step(n) {
  if (!review?.current) return;
  const list = review.events, i = list.indexOf(review.current);
  select(list[(i + list.length + n) % list.length]);
}
function edit(change, add = false) {
  if (busy || !audio) return;
  stop();
  error('');
  try {
    review.revise(change, add);
    dirty = true;
    render();
  } catch (e) { render(); error(e); }
}
function historyMove(redo) {
  if (busy || !review || !(redo ? review.future : review.past).length) return;
  stop();
  error('');
  review.move(redo);
  dirty = true;
  render(redo ? 'Redid last edit.' : 'Undid last edit.');
}
function download(data, type, name) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([data], {type}));
  a.download = 'Soundline-'+name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 30000);
}

function lock(value) {
  busy = value;
  for (const el of document.querySelectorAll('.deck, .edit, .section, .lower, nav, #resume, #save'))
    el.inert = value;
  note(value ? 'Analyzing audio…' : '');
}

function fail(e) {
  worker?.terminate();
  worker = null;
  lock(!audio);
  error(e);
  note(audio ? 'Previous recording retained.' : 'Choose a supported WAV to start.');
}

async function load(file) {
  if (dirty && !confirm('Replace your unsaved review?')) return;
  const id = ++generation;
  stop();
  drag = null;
  worker?.terminate();
  lock(true);
  error('');
  try {
    if (file && file.size > LIMIT) throw Error('Maximum file size is 12 MiB.');
    const bytes = file ? await file.arrayBuffer() : demo();
    if (id !== generation) return;
    const data = decode(bytes);
    if (!crypto.subtle) throw Error('Open the downloaded file locally, or use localhost or HTTPS.');
    const hash = await crypto.subtle.digest('SHA-256', bytes);
    if (id !== generation) return;
    const url = URL.createObjectURL(new Blob([workerSource], {type:'text/javascript'}));
    try { worker = new Worker(url); }
    finally { URL.revokeObjectURL(url); }
    worker.onerror = e => { if (id === generation) fail(e.message || 'Analysis failed.'); };
    worker.onmessage = ({data:result}) => {
      if (id !== generation) return;
      worker.terminate();
      worker = null;
      const nextHeat = makeHeat(result);
      analysis = result;
      heat = nextHeat;
      audio = data;
      digest = Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2,'0')).join('');
      review = new Review(result.events.map(e => ({...e, status:'pending', note:''})), audio.length);
      buffer = null;
      dirty = false;
      zoom = 1;
      offset = 0;
      $('title').textContent = file?.name || 'Dawn sequence';
      $('format').textContent = (file ? '' : 'Synthetic demo  /  ') +
        audio.rate/1000+' kHz  /  '+(audio.channels.length === 1 ? 'Mono' : 'Stereo')+
        '  /  '+(audio.length/audio.rate).toFixed(3)+' s';
      $('duration').textContent = '/ '+clock(audio.length/audio.rate);
      $('details').textContent = (result.bins-1)*2+' FFT · '+(result.hop*1000/audio.rate).toFixed(1)+' ms hop';
      lock(false);
      render();
    };
    worker.postMessage(data);
  } catch (e) { if (id === generation) fail(e); }
}

$('open').onclick = () => $('wav').click();
$('demo').onclick = () => load();
$('wav').onchange = e => {
  const file = e.target.files[0];
  e.target.value = '';
  if (file) load(file);
};
$('resume').onclick = () => $('json').click();
$('json').onchange = async e => {
  const file = e.target.files[0], id = generation;
  e.target.value = '';
  if (!file || busy) return;
  try {
    if (file.size > 2**20) throw Error('Review exceeds 1 MiB.');
    const text = await file.text();
    if (id !== generation) return;
    const restored = restore(text, digest, audio.length);
    if (dirty && !confirm('Replace your unsaved review?')) return;
    stop();
    error('');
    dirty = false;
    review = new Review(restored, audio.length);
    render('Review loaded for this recording.');
  } catch (err) { if (id === generation) error(err); }
};
$('save').onclick = () => {
  const data = {version:1, sha256:digest, rate:audio.rate, length:audio.length, events:review.events};
  download(JSON.stringify(data,null,2), 'application/json', 'review.json');
  dirty = false;
  $('save').textContent = 'Save review';
  note('Review download requested. Keep the original audio with the JSON.');
};
$('clip').onclick = () => {
  const {start,end} = review.current;
  download(encode(audio,start,end), 'audio/wav', 'clip-'+number(review.current)+'.wav');
};
$('export').onclick = () => download(csv(review.events,audio.rate),'text/csv;charset=utf-8','kept.csv');
$('play').onclick = () => play(false);
$('all').onclick = () => play(true);
$('loop').onclick = () => {
  stop();
  loop = !loop;
  $('loop').setAttribute('aria-pressed',String(loop));
};
$('guide').onclick = () => { stop(); $('help').showModal(); };
$('closeHelp').onclick = () => $('help').close();
$('prev').onclick = () => step(-1);
$('next').onclick = () => step(1);
$('undo').onclick = () => historyMove(false);
$('redo').onclick = () => historyMove(true);
$('split').onclick = () => {
  stop();
  $('cutError').textContent = '';
  $('cutTime').value = (findCut(review.current,analysis)/audio.rate).toFixed(6);
  $('cut').showModal();
};
$('cancel').onclick = () => $('cut').close();
$('applyCut').onclick = () => {
  try {
    review.split(Math.round($('cutTime').valueAsNumber * audio.rate));
    $('cut').close();
    dirty = true;
    render('Split complete. The second region is selected.');
  } catch (e) { $('cutError').textContent = e.message; }
};
$('keep').onclick = () => edit({status:'kept'});
$('skip').onclick = () => edit({status:'skipped'});
$('note').onchange = e => edit({note:e.target.value});
for (const key of ['start','end']) {
  $(key).onchange = e => edit({[key]:Math.round(e.target.valueAsNumber * audio.rate),status:'pending'});
}
for (const input of document.querySelectorAll('.edit input'))
  input.onkeydown = e => { if (e.key === 'Enter') input.blur(); };
$('add').onclick = () => {
  const length = Math.min(audio.length, Math.max(1, Math.round(audio.rate * .25)));
  const start = Math.min(audio.length-length,review.current?.end ?? offset);
  edit({start,end:start+length}, true);
  $('start').focus();
  $('start').select();
};

for (const [id,factor] of [['minus',.5],['fit',0],['plus',2]]) {
  $(id).onclick = () => {
    zoom = clamp(zoom*factor,1,64);
    center();
    draw();
  };
}
$('pan').oninput = e => { offset = Number(e.target.value); draw(); };
function at(event) {
  const box = plot.getBoundingClientRect();
  return clamp(offset+Math.round((event.clientX-box.left)*width()/box.width),0,audio.length);
}
plot.onpointerdown = event => {
  if (!audio || busy || !event.isPrimary || event.button !== 0) return;
  stop();
  const sample = at(event), e = review.current, tolerance = 9*width()/plot.clientWidth;
  let mode = 'new';
  if (e) {
    const left = Math.abs(sample-e.start), right = Math.abs(sample-e.end);
    if (Math.min(left,right) <= tolerance) mode = left < right ? 'start' : 'end';
  }
  drag = {sample,mode,origin:event.clientX,entry:e};
  plot.setPointerCapture(event.pointerId);
};
function bounds(event) {
  const {sample,mode,entry} = drag, p = at(event);
  if (mode === 'start') return {start:Math.min(p,entry.end-1),end:entry.end};
  if (mode === 'end') return {start:entry.start,end:Math.max(p,entry.start+1)};
  return {start:Math.min(p,sample),end:Math.max(p,sample)};
}
plot.onpointermove = event => {
  if (drag && event.isPrimary) highlight(bounds(event),drag.mode === 'new' ? '+' : number(drag.entry));
};
plot.onpointerup = event => {
  if (!drag || !event.isPrimary) return;
  const b = bounds(event), {origin,mode,sample} = drag;
  drag = null;
  if (Math.abs(event.clientX-origin) < 3 || b.start === b.end) {
    const match = review.events.find(e => e.start <= sample && sample < e.end);
    if (match) select(match);
    else highlight();
  } else edit({...b,status:'pending'},mode === 'new');
};
plot.onpointercancel = () => { drag = null; if (review) highlight(); };
document.addEventListener('keydown', e => {
  if (busy || !review || $('help').open || $('cut').open || e.target.closest('input,textarea,select') || e.altKey) return;
  const key = e.key.toLowerCase();
  if (e.ctrlKey || e.metaKey) {
    if (key !== 'z') return;
    historyMove(e.shiftKey);
  } else if (key === ' ' && !e.target.closest('button')) play(false);
  else if (key === 'j') step(-1);
  else if (key === 'k') step(1);
  else if (key === 'a' && review.current) edit({status:'kept'});
  else if (key === 's' && review.current) edit({status:'skipped'});
  else if (key === 'escape') stop();
  else return;
  e.preventDefault();
});
window.addEventListener('resize',draw);
window.addEventListener('beforeunload', e => {
  if (dirty) { e.preventDefault(); e.returnValue = true; }
});
load();
