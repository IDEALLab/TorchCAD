// The paper section: an overview of all pages that turns into a scrolling reader and back.
// Both views use the same page elements. Without this script the pages link to the PDF.
(() => {
  const TIME = 420, EASE = 'cubic-bezier(0.215, 0.61, 0.355, 1)', GROUND = '#f3f4f5';
  const $ = id => document.getElementById(id);
  const viewer = $('viewer'), scroller = $('window'), jump = $('jump'), root = document.documentElement;
  const sheets = [...viewer.querySelectorAll('.sheet')];
  const starts = [...jump.options].map(o => +o.value);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const reading = () => viewer.dataset.view === 'reader';
  const isFull = () => document.fullscreenElement === viewer || viewer.classList.contains('full');
  let current = 0, moving = false, place = 0;

  // Load the reading size of the pages near the visible ones. Until then the small image shows.
  // 2.5 image pixels per CSS pixel are enough, also on screens with 3 or more.
  const dense = Math.min(1, 2.5 / devicePixelRatio);
  const sharpen = (sheet, zoom = 1) => { sheet.firstElementChild.sizes = Math.round(sheet.clientWidth * dense * zoom) + 'px'; };
  const near = new IntersectionObserver(
    list => list.forEach(e => e.isIntersecting && sharpen(e.target)), { root: scroller, rootMargin: '100% 0px' });

  // The page on the middle line of the reader is the current one.
  const middle = new IntersectionObserver(
    list => list.forEach(e => e.isIntersecting && !moving && show(sheets.indexOf(e.target))),
    { root: scroller, rootMargin: '-50% 0px' });

  function show(n) {
    current = n;
    $('read').hidden = reading();
    $('count').textContent = `${n + 1} / ${sheets.length}`;
    const start = starts.findLast(p => p <= n + 1), refs = +jump.dataset.refs;
    if (n + 1 >= refs && start < refs) jump.selectedIndex = -1; // the reference list has no name
    else jump.value = start;
  }

  function scrollToPage(n) {
    const gap = parseFloat(getComputedStyle(scroller.firstElementChild).paddingTop);
    scroller.scrollTop += sheets[n].getBoundingClientRect().top - scroller.getBoundingClientRect().top - gap;
    place = scroller.scrollTop / scroller.scrollHeight;
  }

  function setView(view, n) {
    viewer.dataset.view = view;
    scroller.tabIndex = reading() ? 0 : -1;
    sheets.forEach(s => { s.tabIndex = reading() ? -1 : 0; });
    if (reading()) {
      scroller.scrollLeft = 0;
      scrollToPage(n);
    } else {
      scroller.scrollTop = 0; // on a phone the overview is a row, with page n in its middle
      const page = sheets[n].getBoundingClientRect(), row = scroller.getBoundingClientRect();
      scroller.scrollLeft += page.left + page.width / 2 - row.left - row.width / 2;
    }
    show(n);
  }

  // How far the browser window has to scroll so that the new view is in sight.
  function offset(h1) {
    const top = viewer.getBoundingClientRect().top;
    if (reading()) return top < 12 || top + h1 > innerHeight - 12 ? top - Math.max(12, Math.min(120, innerHeight - h1 - 20)) : 0;
    return top < 60 || top > innerHeight - 200 ? top - 100 : 0;
  }

  // Height of the viewer, position of the browser window and clip of the view transition, in one loop.
  function glide(h0, h1) {
    const y0 = scrollY, dy = offset(h1), start = performance.now();
    return new Promise(done => {
      requestAnimationFrame(function step(now) {
        const t = Math.min(1, Math.max(0, (now - start) / TIME)), e = 1 - (1 - t) ** 3;
        viewer.style.height = h0 + (h1 - h0) * e + 'px';
        if (dy) scrollTo({ top: y0 + dy * e, behavior: 'instant' });
        clip(reading() ? e : 0);
        if (t < 1) requestAnimationFrame(step); else done();
      });
    });
  }

  // The pages stay inside the viewer, and off its bar (above or below them) while it is the reader.
  function clip(share) {
    const r = viewer.getBoundingClientRect(), w = scroller.getBoundingClientRect();
    const bar = (w.top - r.top) * share, bottom = reading() ? Math.min(r.bottom, w.bottom) : r.bottom;
    root.style.setProperty('--clip', `${r.top + bar}px ${root.clientWidth - r.right}px ${innerHeight - bottom}px ${r.left}px`);
  }

  async function go(view, n) {
    if (moving || view === viewer.dataset.view) return;
    moving = true;
    if (isFull()) await collapse();
    near.disconnect();
    middle.disconnect();
    sheets[n].parentElement.classList.add('front');
    const h0 = viewer.offsetHeight, first = sheets.map(s => s.getBoundingClientRect());
    let h1;
    const swap = () => {
      setView(view, n);
      h1 = viewer.offsetHeight;
      if (reduced.matches) return;
      viewer.classList.add('moving');
      viewer.style.height = h0 + 'px';
      const ground = [{ backgroundColor: '#fff' }, { backgroundColor: GROUND }];
      viewer.animate(reading() ? ground : ground.reverse(), TIME);
      if (reading()) viewer.querySelector('.tools').animate([{ opacity: 0 }, { opacity: 1 }], TIME);
    };
    try {
      if (reduced.matches) {
        swap();
        scrollBy({ top: offset(h1), behavior: 'instant' });
        await viewer.animate([{ opacity: 0 }, { opacity: 1 }], 120).finished;
      } else if (document.startViewTransition) {
        sheets.forEach((s, i) => { s.style.viewTransitionName = 'page-' + (i + 1); });
        clip(reading() ? 1 : 0);
        const transition = document.startViewTransition(swap);
        await transition.ready;
        await Promise.all([glide(h0, h1), transition.finished]);
      } else {
        swap();
        const moves = sheets.map((s, i) => {
          const a = first[i], b = s.getBoundingClientRect();
          return s.animate([
            { transformOrigin: '0 0', transform: `translate(${a.left - b.left}px, ${a.top - b.top}px) scale(${a.width / b.width})` },
            { transformOrigin: '0 0', transform: 'none' },
          ], { duration: TIME, easing: EASE }).finished;
        });
        await Promise.all([glide(h0, h1), ...moves]);
      }
    } catch (error) {
      if (viewer.dataset.view !== view) setView(view, n); // transition skipped, for example in a hidden tab
    }
    viewer.style.height = '';
    viewer.classList.remove('moving');
    sheets.forEach(s => { s.style.viewTransitionName = ''; });
    sheets[n].parentElement.classList.remove('front');
    moving = false;
    if (reading()) {
      scrollToPage(n);
      sheets.forEach(s => { near.observe(s); middle.observe(s); });
      scroller.focus({ preventScroll: true });
    } else {
      sheets[n].focus({ preventScroll: true });
      sheets[n].classList.add('mark');
      setTimeout(() => sheets[n].classList.remove('mark'), 1400);
    }
  }

  // Expand to the whole screen, with a fixed layer where the Fullscreen API is missing.
  function layout(full) {
    viewer.classList.toggle('full', full);
    root.classList.toggle('locked', full);
    $('expand').textContent = full ? 'Close' : 'Expand';
  }
  async function expand() {
    try { await viewer.requestFullscreen(); } catch { /* fixed layer */ }
    layout(true);
    scroller.focus({ preventScroll: true });
  }
  async function collapse() {
    if (document.fullscreenElement) await document.exitFullscreen();
    layout(false);
    await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  }
  document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) layout(false); });

  // Pinch zoom: load a sharper image of the pages in view.
  let zooming;
  window.visualViewport?.addEventListener('resize', () => {
    clearTimeout(zooming);
    zooming = setTimeout(() => {
      if (!reading() || visualViewport.scale < 1.3) return;
      sheets.slice(Math.max(0, current - 1), current + 2).forEach(s => sharpen(s, visualViewport.scale));
    }, 200);
  });

  // Keep the reading position when the page width changes.
  scroller.addEventListener('scroll', () => { if (!moving && reading()) place = scroller.scrollTop / scroller.scrollHeight; }, { passive: true });
  new ResizeObserver(() => {
    if (!reading() || moving) return;
    scroller.scrollTop = place * scroller.scrollHeight;
    sharpen(sheets[current]);
  }).observe(scroller);

  sheets.forEach((sheet, n) => {
    let wait;
    sheet.setAttribute('role', 'button');
    // a short stay of the pointer already loads the reading size
    sheet.addEventListener('pointerenter', event => {
      if (event.pointerType !== 'mouse') return;
      wait = setTimeout(() => { if (!reading()) sheet.firstElementChild.sizes = '900px'; }, 150); });
    sheet.addEventListener('pointerleave', () => clearTimeout(wait));
    sheet.addEventListener('click', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey) return; // opens the PDF as a link
      event.preventDefault();
      go('reader', n);
    });
    sheet.addEventListener('keydown', event => {
      if (event.key === ' ' && !reading()) { event.preventDefault(); go('reader', n); }
    });
  });
  $('read').hidden = false;
  $('read').onclick = () => go('reader', 0);
  $('overview').onclick = () => go('overview', current);
  $('expand').onclick = () => isFull() ? collapse() : expand();
  jump.onchange = () => { const n = jump.value - 1; scrollToPage(n); show(n); };
  viewer.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !reading()) return;
    if (isFull()) collapse(); else go('overview', current);
  });
  scroller.tabIndex = -1;
})();
