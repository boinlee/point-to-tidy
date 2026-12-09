document.querySelectorAll('[data-tab]').forEach(button => {
  button.onclick = () => {
    document.querySelectorAll('.page').forEach(page => page.hidden = page.id !== button.dataset.tab);
    document.querySelectorAll('[data-tab]').forEach(item => item.classList.toggle('active', item === button));
    location.hash = button.dataset.tab;
  };
});
document.querySelector(`[data-tab="${location.hash === '#guide' ? 'guide' : 'studio'}"]`).click();
document.querySelectorAll('[data-step]').forEach(button => {
  button.onclick = () => {
    const plan = button.dataset.step === 'plan';
    document.body.classList.toggle('mobile-plan', plan);
    document.querySelectorAll('.mobile-stepbar [data-step]').forEach(item => item.setAttribute('aria-pressed', item.dataset.step === button.dataset.step));
    window.scrollTo({top:0,behavior:'instant'});
  };
});
