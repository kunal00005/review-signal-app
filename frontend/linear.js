// Mirror ml/data.py and ml/representation.py. Each TF-IDF block has its own L2 norm.
export function classify(model, text) {
  const words =
    text
      .toLowerCase()
      .replaceAll("’", "'")
      .replaceAll("won't", "will not")
      .replaceAll("can't", "can not")
      .replaceAll("n't", " not")
      .replaceAll("cannot", "can not")
      .match(/[\p{L}\p{N}]+/gu) || [];
  if (!words.length) throw Error("Missing review text");
  const scores = model.bias.slice();
  let known = false;
  for (let block = 0; block < 2; block++) {
    const vocab = model.vocab[block],
      counts = new Map();
    function add(term) {
      const feature = vocab[term];
      if (Array.isArray(feature))
        counts.set(feature, (counts.get(feature) || 0) + 1);
    }
    let prev;
    for (const word of words) {
      if (block === 0) {
        if ([...word].length < 2) continue;
        add(word);
        if (prev) add(prev + " " + word);
        prev = word;
      } else {
        const padded = [" ", ...word, " "];
        for (let n = 3; n <= 5; n++) {
          for (let i = 0; i + n <= padded.length; i++)
            add(padded.slice(i, i + n).join(""));
          if (n >= padded.length) break;
        }
      }
    }
    if (!counts.size) continue;
    known = true;
    const sums = scores.map(() => 0);
    let norm = 0;
    for (const [[idf, index], count] of counts) {
      const tfidf = (1 + Math.log(count)) * idf;
      norm += tfidf * tfidf;
      for (let j = 0; j < sums.length; j++)
        sums[j] += tfidf * model.coef[j][index];
    }
    for (let j = 0; j < sums.length; j++)
      scores[j] += (sums[j] * (block ? model.charWeight : 1)) / Math.sqrt(norm);
  }
  if (!known) return [model.labels.length, 0];
  const logits = model.calibration.map((row, i) =>
    row.reduce((v, c, j) => v + c * scores[j], model.intercept[i]),
  );
  if (logits.length === 1) logits.unshift(0);
  const max = Math.max(...logits);
  const probs = logits.map((x) => Math.exp(x - max));
  let best = 0;
  for (let j = 1; j < probs.length; j++)
    if (probs[j] * model.weights[j] > probs[best] * model.weights[best])
      best = j;
  return [best, probs[best] / probs.reduce((a, b) => a + b)];
}
