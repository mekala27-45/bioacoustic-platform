// Every truth can be used once. Reassign earlier matches when that permits
// a longer matching. The objective is count at IoU >= 0.50, not summed IoU.
export function match(predicted, truth) {
  const edges = predicted.map(p => truth.flatMap((t, j) => {
    const overlap = Math.max(0, Math.min(t.end,p.end)-Math.max(t.start,p.start));
    const union = t.end-t.start+p.end-p.start-overlap;
    return overlap > 0 && 2*overlap >= union ? [j] : [];
  }));
  const owner = new Int32Array(truth.length).fill(-1);
  function assign(i, visited) {
    for (const j of edges[i]) {
      if (visited[j]) continue;
      visited[j] = 1;
      if (owner[j] < 0 || assign(owner[j], visited)) {
        owner[j] = i;
        return true;
      }
    }
    return false;
  }
  predicted.forEach((_, i) => assign(i, new Uint8Array(truth.length)));
  return Array.from(owner).flatMap((i,j) => i < 0 ? [] : [{prediction:i, truth:j}]);
}
