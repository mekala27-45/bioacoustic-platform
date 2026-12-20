export function validBounds({start, end}, length) {
  return Number.isInteger(start) && Number.isInteger(end) && start >= 0 && start < end && end <= length;
}

export function restore(text, digest, length) {
  const data = JSON.parse(text);
  if (data?.version !== 1 || data.sha256 !== digest)
    throw Error('Open the identical WAV and a version 1 Soundline review.');
  if (!Array.isArray(data.events) || data.events.length > 1000)
    throw Error('Expected at most 1,000 regions.');
  return data.events.map(e => {
    if (!e || !validBounds(e, length) || !['kept','pending','skipped'].includes(e.status) ||
        typeof e.note !== 'string' || e.note.length > 100)
      throw Error('Invalid review entry. Nothing was replaced.');
    return {start: e.start, end: e.end, status: e.status, note: e.note};
  });
}

export function order(events) {
  return events.slice().sort((a,b) => a.start - b.start || a.end - b.end);
}

// Regions are immutable. History stores references to unchanged regions and the active selection.
export class Review {
  constructor(events, length) {
    this.length = length;
    this.events = order(events);
    this.current = this.events[0];
    this.past = [];
    this.future = [];
  }
  save(stack) {
    stack.push({events:this.events, current:this.current});
    if (stack.length > 100) stack.shift();
  }
  revise(change, add = false) {
    if (add && this.events.length >= 1000) throw Error('Limit of 1,000 regions reached.');
    const entry = {...(add ? {status:'pending', note:''} : this.current), ...change};
    if (!validBounds(entry, this.length)) throw Error('Use a start before the end, inside this recording.');
    this.save(this.past);
    this.future = [];
    const others = add ? this.events : this.events.filter(e => e !== this.current);
    this.current = entry;
    this.events = order([...others, entry]);
  }
  move(redo) {
    const [from, to] = redo ? [this.future, this.past] : [this.past, this.future];
    if (from.length) {
      this.save(to);
      Object.assign(this, from.pop());
    }
  }
  split(at) {
    const e = this.current;
    if (!e || !Number.isInteger(at) || at <= e.start || at >= e.end)
      throw Error('Place the cut inside this region.');
    if (this.events.length >= 1000) throw Error('Limit of 1,000 regions reached.');
    this.save(this.past);
    this.future = [];
    const left = {...e, end:at, status:'pending'};
    const right = {...e, start:at, status:'pending'};
    this.events = order([...this.events.filter(item => item !== e), left, right]);
    this.current = right;
  }
}

export function findCut({start,end}, {hop,db}) {
  const margin = Math.max(1, Math.ceil((end-start)/5));
  let cut = Math.floor((start+end)/2), low = Infinity;
  for (let i = Math.ceil((start+margin)/hop); (i+1)*hop <= end-margin; i++) {
    if (db[i] < low) {
      low = db[i];
      cut = i*hop + Math.floor(hop/2);
    }
  }
  return cut;
}

export function csv(events, rate) {
  const rows = ['start_sample,end_sample,start_s,end_s,sample_rate,note'];
  for (const e of events.filter(e => e.status === 'kept')) {
    let note = e.note.replace(/[\x00-\x1f]/g, ' ').replace(/"/g, '""');
    if (/^\s*[=+@-]/.test(note)) note = "'" + note;
    rows.push([e.start,e.end,(e.start/rate).toFixed(6),(e.end/rate).toFixed(6),rate,
               '"' + note + '"'].join(','));
  }
  return rows.join('\r\n') + '\r\n';
}
