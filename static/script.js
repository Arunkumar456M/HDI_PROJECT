// Updates an indicator's range-fill bar live as the user types, so the
// console gives instant feedback on where a value sits on the global range.
function updateIndicator(input) {
  const wrapper = input.closest('.indicator');
  if (!wrapper) return;

  const min = parseFloat(wrapper.dataset.min);
  const max = parseFloat(wrapper.dataset.max);
  const fill = wrapper.querySelector('.range-fill');
  if (!fill || isNaN(min) || isNaN(max)) return;

  const value = parseFloat(input.value);
  if (isNaN(value)) {
    fill.style.width = '0%';
    return;
  }

  let pct = ((value - min) / (max - min)) * 100;
  pct = Math.max(0, Math.min(100, pct));
  fill.style.width = pct + '%';
}

// Animate the gauge needle into place on load, if a prediction was made.
document.addEventListener('DOMContentLoaded', () => {
  const needle = document.querySelector('.gauge-needle');
  if (needle) {
    const target = parseFloat(needle.dataset.target);
    if (!isNaN(target)) {
      requestAnimationFrame(() => {
        requestAnimationFrame(() => {
          needle.style.left = target + '%';
        });
      });
    }
  }

  // If the result panel has content, scroll it gently into view on small screens.
  const result = document.querySelector('.result:not(.result-empty)');
  if (result && window.innerWidth < 860) {
    result.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }
});
