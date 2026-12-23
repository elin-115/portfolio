// 첫 화면: AI 결과와 실제 화면 비교 손잡이
const frame = document.querySelector('.lens__frame');
const range = document.querySelector('.lens__range');
const setLens = (v) => { frame.style.setProperty('--p', `${v}%`); range.value = v; };
let touched = false;
range.addEventListener('input', () => { touched = true; setLens(range.value); });
setLens(range.value);
// 처음 한 번만 전체 데이터에서 절반으로 움직여, 끌 수 있다는 것을 알려 준다
if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const from = 100, to = 44, ms = 1400, t0 = performance.now() + 500;
  setLens(from);
  requestAnimationFrame(function step(now) {
    if (touched) return;
    const k = Math.min(Math.max((now - t0) / ms, 0), 1);
    setLens(to + (from - to) * (1 - k) ** 3);
    if (k < 1) requestAnimationFrame(step);
  });
}

// 데모 1: 3초마다 묻기와 SSE 비교. 답이 나온 뒤 화면에 뜨는 시각만 다르다
const READY = 4, POLL = 3, SPAN = 7;
const SHOW = { poll: Math.ceil(READY / POLL) * POLL, sse: READY };
const sseBox = document.getElementById('demo-sse');
sseBox.querySelector('[data-run]').addEventListener('click', (e) => {
  const btn = e.currentTarget, t0 = performance.now();
  btn.disabled = true;
  sseBox.querySelectorAll('.lane').forEach((l) => l.classList.remove('is-done'));
  requestAnimationFrame(function step(now) {
    const s = Math.max((now - t0) / 1000, 0);
    for (const key of Object.keys(SHOW)) {
      const bar = sseBox.querySelector(`[data-lane="${key}"]`), done = s >= SHOW[key];
      bar.querySelector('span').style.width = `${Math.min(s, SHOW[key]) / SPAN * 100}%`;
      bar.closest('.lane').classList.toggle('is-done', done);
      sseBox.querySelector(`[data-out="${key}"]`).textContent = done ? `${SHOW[key]}초에 표시` : `${s.toFixed(1)}초`;
    }
    if (s < SHOW.poll) return requestAnimationFrame(step);
    btn.disabled = false;
    btn.textContent = '다시 요청하기';
  });
});

// 데모 2: 두 탭이 BroadcastChannel로 계정 변경을 주고받는다
const tabBox = document.getElementById('demo-tab');
const tabBtn = tabBox.querySelector('[data-run]');
const channels = [1, 2].map(() => new BroadcastChannel('portfolio-tab-demo'));
const showTab = (n, text, out) => {
  const tab = tabBox.querySelector(`[data-tab="${n}"]`);
  tab.querySelector('.tab__user').textContent = text;
  tab.classList.toggle('is-out', out);
};
const resetTabs = () => { showTab(1, '지연 님으로 로그인됨', false); showTab(2, '지연 님으로 로그인됨', false); tabBtn.textContent = '탭 2에서 다른 계정으로 로그인'; };
channels[0].onmessage = () => showTab(1, '다른 탭에서 계정이 바뀌었어요.\n다시 로그인해 주세요', true);
let switched = false;
tabBtn.addEventListener('click', () => {
  switched = !switched;
  if (!switched) return resetTabs();
  showTab(2, '짝꿍 님으로 로그인됨', false);
  channels[1].postMessage('account-changed');
  tabBtn.textContent = '처음으로 되돌리기';
});
resetTabs();

// 데모 3: 칸마다 오류를 보여주고 첫 오류 칸으로 초점 이동
const CHECK = {
  name: (v) => (v ? '' : '이름을 입력해 주세요.'),
  email: (v) => (/^\S+@\S+\.\S+$/.test(v) ? '' : '이메일 형식으로 입력해 주세요.'),
  year: (v) => (/^(19|20)\d{2}$/.test(v) && +v <= new Date().getFullYear() ? '' : '태어난 해를 네 자리로 입력해 주세요.'),
};
const form = document.querySelector('#demo-form form');
const status = form.querySelector('[role="status"]');
const validate = (input) => {
  const msg = CHECK[input.dataset.check](input.value.trim());
  input.setAttribute('aria-invalid', String(Boolean(msg)));
  document.getElementById(input.getAttribute('aria-describedby')).textContent = msg;
  return !msg;
};
form.addEventListener('submit', (e) => {
  e.preventDefault();
  const bad = [...form.querySelectorAll('input')].filter((i) => !validate(i));
  if (bad[0]) bad[0].focus();
  status.textContent = bad.length ? `${bad.length}칸을 고쳐 주세요. 첫 번째 칸으로 옮겼어요.` : '모두 맞게 입력했어요. 값은 저장하거나 보내지 않았습니다.';
});
form.addEventListener('input', (e) => { if (e.target.getAttribute('aria-invalid') === 'true') validate(e.target); });
