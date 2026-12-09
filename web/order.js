(() => {
  const el = id => document.getElementById(id);
  const names = {box_left: '왼쪽 박스', box_right: '오른쪽 박스', tray_lift: '트레이 들기'};
  let stored = null, draft = ['box_right', 'box_left'], trayLift = false, busy = false;
  const allSteps = () => [...draft, ...(trayLift ? ['tray_lift'] : [])];
  function render(message) {
    const changed = !stored || draft.join() !== stored.order.join() || trayLift !== !!stored.tray_lift;
    el('order-left').setAttribute('aria-pressed', draft[0] === 'box_left');
    el('order-right').setAttribute('aria-pressed', draft[0] === 'box_right');
    el('tray-lift').checked = trayLift;
    el('tray-lift').disabled = busy;
    el('tray-choice-label').textContent = trayLift ? '선택됨 · 마지막 동작에 추가' : '추가 선택';
    el('order-steps').replaceChildren(...allSteps().map((id, i) => {
      const item = document.createElement('li');
      const num = document.createElement('span'); num.className = 'step-number'; num.textContent = i + 1;
      const copy = document.createElement('div');
      const title = document.createElement('strong'); title.textContent = names[id];
      const detail = document.createElement('span'); detail.textContent = id === 'tray_lift' ? '박스를 모두 담은 뒤 들어 올리기' : '집어서 트레이에 놓기';
      copy.append(title, detail); item.append(num, copy); return item;
    }));
    el('order-summary').textContent = allSteps().map(id => names[id]).join(' → ');
    el('order-confirm').disabled = busy || !stored || (!changed && stored.saved);
    el('order-cancel').disabled = busy || !stored || !changed;
    for (const id of ['order-left', 'order-right', 'order-swap']) el(id).disabled = busy;
    el('order-badge').textContent = !stored ? '불러오는 중' : changed ? '수정 중' : stored.saved ? '저장된 계획' : '기본 순서';
    el('order-status').textContent = message || (changed ? '선택한 동작과 순서를 확인한 뒤 확정해 주세요.' : stored?.saved ? '확정한 계획을 불러왔습니다.' : '먼저 집을 박스를 선택하세요.');
  }
  async function load(message) {
    try {
      const response = await fetch('/api/plan', {cache: 'no-store'});
      if (!response.ok) throw Error('작업계획을 불러오지 못했습니다. 로컬 서버를 확인하세요.');
      stored = await response.json(); draft = [...stored.order]; trayLift = !!stored.tray_lift; render(message);
    } catch (error) { render(error.message); }
  }
  function choose(order) {
    if (busy) return;
    
    draft = order; render();
  }
  el('order-left').onclick = () => choose(['box_left', 'box_right']);
  el('order-right').onclick = () => choose(['box_right', 'box_left']);
  el('order-swap').onclick = () => choose([...draft].reverse());
  el('tray-lift').onchange = () => { if (busy) return; trayLift = el('tray-lift').checked;  render(); };
  el('order-cancel').onclick = () => { draft = [...stored.order]; trayLift = !!stored.tray_lift; render('저장된 계획으로 되돌렸습니다.'); };
  el('order-reload').onclick = () => load();
  el('order-confirm').onclick = async () => {
    if (busy || !stored) return;
    busy = true; render('작업 순서를 저장하고 있습니다…');
    try {
      const response = await fetch('/api/plan', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({order: draft, tray_lift: trayLift, revision: stored.revision})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || '저장하지 못했습니다.');
      stored = result; draft = [...stored.order]; trayLift = !!stored.tray_lift; busy = false;
      render('계획 확정 완료 · ' + allSteps().map(id => names[id]).join(' → '));
    } catch (error) { busy = false; render(error.message); }
  };
  el('order-download').onclick = () => {
    if (!stored?.saved) { render('먼저 작업 순서를 확정해 주세요.'); return; }
    const url = URL.createObjectURL(new Blob([JSON.stringify(stored, null, 2)], {type: 'application/json'}));
    const a = document.createElement('a'); a.href = url; a.download = 'point-to-tidy-order.json'; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  window.addEventListener('point-command', event => {
    if (busy) return;
    const {first, lift} = event.detail;
    if (first) draft = first === 'left' ? ['box_left', 'box_right'] : ['box_right', 'box_left'];
    if (typeof lift === 'boolean') trayLift = lift;
    render('지시를 반영했습니다. 동작과 순서를 확인한 뒤 확정해 주세요.');
  });
  load();
})();
