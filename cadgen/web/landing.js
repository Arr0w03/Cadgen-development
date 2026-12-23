(() => {
  window.CadgenAuth?.protectWorkspaceLinks();
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const header = document.querySelector('.site-header');
  const menuButton = document.querySelector('.menu-toggle');
  const navigation = document.querySelector('#navigation');
  const closeMenu = () => {
    menuButton.setAttribute('aria-expanded', 'false');
    menuButton.setAttribute('aria-label', 'Open navigation');
    navigation.classList.remove('open');
  };
  menuButton.addEventListener('click', () => {
    const open = menuButton.getAttribute('aria-expanded') !== 'true';
    menuButton.setAttribute('aria-expanded', String(open));
    menuButton.setAttribute('aria-label', open ? 'Close navigation' : 'Open navigation');
    navigation.classList.toggle('open', open);
  });
  navigation.querySelectorAll('a').forEach(link => link.addEventListener('click', closeMenu));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menuButton.getAttribute('aria-expanded') === 'true') {
      closeMenu();
      menuButton.focus();
    }
  });
  const updateHeader = () => header.classList.toggle('scrolled', window.scrollY > 15);
  window.addEventListener('scroll', updateHeader, { passive: true });
  updateHeader();

  if ('IntersectionObserver' in window && !reducedMotion.matches) {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08, rootMargin: '0px 0px -25px 0px' });
    document.body.classList.add('motion-ready');
    document.querySelectorAll('.reveal').forEach(element => observer.observe(element));
  }

  const tabs = [...document.querySelectorAll('[role="tab"]')];
  const activateTab = tab => {
    tabs.forEach(item => {
      const active = item === tab;
      item.setAttribute('aria-selected', String(active));
      item.tabIndex = active ? 0 : -1;
      document.getElementById(item.getAttribute('aria-controls')).hidden = !active;
    });
  };
  tabs.forEach((tab, index) => {
    tab.addEventListener('click', () => activateTab(tab));
    tab.addEventListener('keydown', event => {
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next !== undefined) {
        event.preventDefault();
        activateTab(tabs[next]);
        tabs[next].focus();
      }
    });
  });

  // Orthographic preview of the built-in ring. Dimensions are in millimeters.
  const original = { bore: 18, height: 22, scale: 1 };
  const edits = {
    bore: { ...original, bore: 22 },
    height: { ...original, height: 30 },
    scale: { ...original, scale: 1.2 },
  };
  const commands = document.querySelectorAll('[data-edit]');
  const compare = document.querySelector('#compare-edit');
  const tryEdit = document.querySelector('#try-edit');
  const [flange, ledge, hub, face, bore] = document.querySelector('#ring-shape').children;
  const [lines, label] = document.querySelector('#ring-dimension').children;
  let choice = 'bore';
  let comparing = false;
  let current = edits[choice];
  let animation;

  function drawRing(part) {
    const pixelsPerMm = 7.2;
    const unit = pixelsPerMm * part.scale;
    const tilt = 0.42;
    const vertical = unit * Math.sqrt(1 - tilt ** 2);
    const outer = 24 * unit;
    const inner = part.bore / 2 * unit;
    const neck = 14 * unit;
    const x = choice === 'height' ? 240 : 270;
    const top = 225 - part.height * vertical / 2;
    const bottom = top + part.height * vertical;
    const step = bottom - 8 * vertical;

    function surface(element, radius, y) {
      element.setAttribute('cx', x);
      element.setAttribute('cy', y);
      element.setAttribute('rx', radius);
      element.setAttribute('ry', radius * tilt);
    }
    function wall(element, radius, from, to) {
      const arc = `A${radius} ${radius * tilt}`;
      element.setAttribute('d', `M${x - radius} ${from}
        V${to} ${arc} 0 0 0 ${x + radius} ${to}
        V${from} ${arc} 0 0 1 ${x - radius} ${from}Z`);
    }
    wall(flange, outer, step, bottom);
    surface(ledge, outer, step);
    wall(hub, neck, top, step);
    surface(face, neck, top);
    surface(bore, inner, top);

    if (choice === 'height') {
      label.textContent = `${Math.round(part.height * 10) / 10} mm`;
      label.setAttribute('x', 468);
      label.setAttribute('y', 231);
      lines.setAttribute('d', `M${x + neck + 5} ${top}H436 M${x + outer + 5} ${bottom}H436
        M430 ${top}V${bottom} M426 ${top + 9}l4 -9 4 9 M426 ${bottom - 9}l4 9 4 -9`);
    } else {
      const radius = choice === 'bore' ? inner : outer;
      const y = choice === 'bore' ? top : step;
      const left = x - radius, right = x + radius;
      label.textContent = `Ø${Math.round(20 * radius / pixelsPerMm) / 10} mm`;
      label.setAttribute('x', x);
      label.setAttribute('y', 33);
      lines.setAttribute('d', `M${left} ${y - 5}V43 M${right} ${y - 5}V43
        M${left} 49H${right} M${left + 9} 45l-9 4 9 4 M${right - 9} 45l9 4 -9 4`);
    }
  }

  function updatePreview() {
    const target = comparing ? original : edits[choice];
    const start = current;
    const started = performance.now();
    cancelAnimationFrame(animation);
    function tick(now) {
      const progress = Math.min(1, Math.max(0, now - started) / 480);
      const t = 1 - (1 - progress) ** 3;
      const tween = key => start[key] + (target[key] - start[key]) * t;
      current = { bore: tween('bore'), height: tween('height'), scale: tween('scale') };
      drawRing(current);
      if (progress < 1) animation = requestAnimationFrame(tick);
    }
    if (start === target || reducedMotion.matches) {
      current = target;
      drawRing(current);
    } else {
      animation = requestAnimationFrame(tick);
    }
    const summary = {
      bore: 'Bore Ø' + target.bore,
      height: 'Height ' + target.height,
      scale: 'Outer Ø' + (48 * target.scale).toFixed(1).replace(/\.0$/, ''),
    };
    document.querySelector('#demo-measure').textContent = summary[choice] + ' mm';
    compare.textContent = comparing ? 'Show edit' : 'Show original';
    tryEdit.href = '/app?sample=ring&edit=' + choice;
    commands.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.edit === choice)));
  }

  commands.forEach(button => button.addEventListener('click', () => {
    choice = button.dataset.edit;
    comparing = false;
    updatePreview();
  }));
  compare.addEventListener('click', () => {
    comparing = !comparing;
    updatePreview();
  });
  updatePreview();

  const comparison = document.querySelector('.profile-compare');
  const slider = comparison.querySelector('input');
  function revealProfile(value) {
    comparison.style.setProperty('--split', value + '%');
    slider.setAttribute('aria-valuetext', value + '% drawing, ' + (100 - value) + '% solid');
  }
  slider.addEventListener('input', () => revealProfile(slider.valueAsNumber));
  document.querySelectorAll('[data-profile]').forEach(button => {
    button.addEventListener('click', () => {
      slider.value = button.dataset.profile;
      revealProfile(slider.valueAsNumber);
    });
  });
  revealProfile(slider.valueAsNumber);

  // Load the workspace converters only after a visitor chooses a download.
  const partPicker = document.querySelector('#export-part');
  const exportStatus = document.querySelector('#export-status');
  const downloads = document.querySelectorAll('[data-format]');
  async function downloadSample(format) {
    const source = partPicker.value;
    partPicker.disabled = true;
    downloads.forEach(button => button.disabled = true);
    exportStatus.textContent = 'Preparing ' + format.toUpperCase() + '…';
    let geometry;
    try {
      const [cad, response] = await Promise.all([
        import('/cad-formats.js'),
        fetch('/assets/' + source),
      ]);
      if (!response.ok) throw new Error('Sample unavailable');
      const part = await cad.loadAnyCadFile(await response.arrayBuffer(), source);
      geometry = part.geometry;
      const { blob, filename } = await cad.exportCadGeometry(geometry, format, source);
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = filename;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
      exportStatus.textContent = 'Download started for ' + filename;
    } catch (error) {
      console.error(error);
      exportStatus.textContent = 'Couldn’t prepare the file. Please try again.';
    } finally {
      geometry?.dispose();
      partPicker.disabled = false;
      downloads.forEach(button => button.disabled = false);
    }
  }
  partPicker.addEventListener('change', () => { exportStatus.textContent = ''; });
  downloads.forEach(button => {
    button.addEventListener('click', () => downloadSample(button.dataset.format));
  });

  const questions = [...document.querySelectorAll('.faq-question')];
  const setExpanded = (question, expanded) => {
    question.setAttribute('aria-expanded', String(expanded));
    question.closest('.faq-item').classList.toggle('is-open', expanded);
    document.getElementById(question.getAttribute('aria-controls')).inert = !expanded;
  };
  questions.forEach(question => question.addEventListener('click', () => {
    const expand = question.getAttribute('aria-expanded') !== 'true';
    questions.forEach(item => setExpanded(item, item === question && expand));
  }));
})();
