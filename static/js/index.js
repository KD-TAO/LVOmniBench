document.addEventListener('DOMContentLoaded', function() {
  // Lightweight, zero-dependency carousel for Dataset Statistics
  const carousels = document.querySelectorAll('.lv-carousel');
  carousels.forEach(function(carousel) {
    const track = carousel.querySelector('.lv-carousel-track');
    const slides = Array.from(carousel.querySelectorAll('.lv-carousel-slide'));
    const prevBtn = carousel.querySelector('.lv-carousel-prev');
    const nextBtn = carousel.querySelector('.lv-carousel-next');
    const dots = Array.from(carousel.querySelectorAll('.lv-carousel-dot'));
    if (!track || slides.length === 0) return;

    let current = 0;

    function goTo(index) {
      current = (index + slides.length) % slides.length;
      track.style.transform = 'translateX(-' + (current * 100) + '%)';
      slides.forEach(function(slide, i) {
        slide.setAttribute('aria-hidden', i === current ? 'false' : 'true');
      });
      dots.forEach(function(dot, i) {
        dot.classList.toggle('is-active', i === current);
        dot.setAttribute('aria-selected', i === current ? 'true' : 'false');
      });
    }

    if (prevBtn) {
      prevBtn.addEventListener('click', function() {
        goTo(current - 1);
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener('click', function() {
        goTo(current + 1);
      });
    }
    dots.forEach(function(dot, i) {
      dot.addEventListener('click', function() {
        goTo(i);
      });
    });

    // Touch swipe support
    let startX = 0;
    track.addEventListener('touchstart', function(e) {
      if (e.touches.length === 1) startX = e.touches[0].clientX;
    }, { passive: true });
    track.addEventListener('touchend', function(e) {
      if (!e.changedTouches.length) return;
      const dx = e.changedTouches[0].clientX - startX;
      if (Math.abs(dx) > 40) {
        goTo(dx < 0 ? current + 1 : current - 1);
      }
    }, { passive: true });

    goTo(0);
  });

  // BibTeX one-click copy
  const copyBtn = document.getElementById('copy-bibtex-btn');
  const bibtexCode = document.getElementById('bibtex-code');
  if (copyBtn && bibtexCode) {
    copyBtn.addEventListener('click', function() {
      const text = bibtexCode.textContent.trim();
      const setCopied = function() {
        const label = copyBtn.querySelector('span:last-child');
        if (!label) return;
        const original = label.textContent;
        label.textContent = 'Copied';
        copyBtn.classList.add('is-copied');
        setTimeout(function() {
          label.textContent = original;
          copyBtn.classList.remove('is-copied');
        }, 1800);
      };

      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(setCopied).catch(function() {
          fallbackCopy(text, setCopied);
        });
      } else {
        fallbackCopy(text, setCopied);
      }
    });
  }

  function fallbackCopy(text, onDone) {
    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.style.position = 'fixed';
    textarea.style.opacity = '0';
    document.body.appendChild(textarea);
    textarea.select();
    try {
      document.execCommand('copy');
      onDone();
    } catch (e) {
      // ignore
    }
    document.body.removeChild(textarea);
  }
});
