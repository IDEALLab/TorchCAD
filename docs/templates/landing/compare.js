// The before/after picture of the interference section: a range input moves the split, three buttons change the step.
// Without this script the picture stays split in the middle and the controls are hidden.
(() => {
  const figure = document.getElementById('compare');
  const stage = figure.querySelector('.stage'), range = figure.querySelector('input');
  const images = [...stage.querySelectorAll('img[data-step]')], buttons = [...figure.querySelectorAll('button')];
  let step = 'battery';

  // The value is the share of the picture that shows the initial design.
  function split() {
    stage.style.setProperty('--split', range.value + '%');
    range.setAttribute('aria-valuetext', `${Math.round(range.value)}% initial design`);
  }

  // Change the step once both new images are ready, so that the picture is never empty.
  async function show(name) {
    step = name;
    buttons.forEach(b => b.setAttribute('aria-pressed', b.dataset.step === name));
    const pair = images.filter(i => i.dataset.step === name);
    pair.forEach(i => { i.loading = 'eager'; });
    await Promise.allSettled(pair.map(i => i.decode()));
    if (step !== name) return; // another button was pressed meanwhile
    images.forEach(i => { i.hidden = i.dataset.step !== name; });
  }

  // Load the other steps when the picture comes into view.
  new IntersectionObserver((list, observer) => {
    if (!list.some(e => e.isIntersecting)) return;
    images.forEach(i => { i.loading = 'eager'; });
    observer.disconnect();
  }).observe(stage);

  range.addEventListener('input', split);
  // A vertical swipe scrolls the page. Undo the jump that its first touch made.
  let before;
  range.addEventListener('pointerdown', () => { before = range.value; });
  range.addEventListener('pointercancel', () => { range.value = before; split(); });
  buttons.forEach(b => { b.onclick = () => show(b.dataset.step); });
  split(); // the browser may have kept an earlier value
})();

// Tidy text blocks: make each feature paragraph as narrow as it can be with the same number of lines.
// The justified lines then need little extra space, and the last line is about as long as the others.
(() => {
  const paragraphs = [...document.querySelectorAll('.row .text p')];
  function tidy() {
    for (const p of paragraphs) {
      p.style.width = '';
      const height = p.offsetHeight;
      let low = p.offsetWidth * 0.6, high = p.offsetWidth;
      while (high - low > 1) {
        const mid = (low + high) / 2;
        p.style.width = mid + 'px';
        if (p.offsetHeight > height) low = mid; else high = mid;
      }
      p.style.width = Math.ceil(high) + 'px';
    }
  }
  document.fonts.ready.then(tidy);
  let timer;
  addEventListener('resize', () => { clearTimeout(timer); timer = setTimeout(tidy, 100); });
})();
