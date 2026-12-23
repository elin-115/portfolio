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

// 데모 3: 답 아래에 근거 화면 버튼과 이어서 물을 질문을 붙인다. 답은 예시이고 문구와 모양은 실제 챗봇과 같다
const NEXT_QUESTION = '오늘의 한 가지랑 그 이유 알려 줘';
const ANSWERS = {
  '나 오늘 너무 짜게 먹었나?': { text: '12월 23일 기록한 2끼 기준으로 나트륨은 1,820mg이에요. 하루 기준치의 91%예요.', source: '식단 화면 가기', next: NEXT_QUESTION },
  [NEXT_QUESTION]: { text: "오늘의 한 가지는 '점심 먹고 10분 걷기'예요. 식후 가볍게 걸으면 혈당 관리에 도움이 된다고 질병관리청 안내에 있어요.", source: '홈 카드에서 보기' },
};
const chatBox = document.getElementById('demo-chat');
const chat = chatBox.querySelector('.chat'), chatBtn = chatBox.querySelector('[data-run]'), chatNote = chatBox.querySelector('.demo__note');
const [firstQuestion, chatNoteText] = [chatBtn.textContent, chatNote.textContent];
const add = (tag, text, cls = '') => {
  const el = document.createElement(tag);
  if (tag === 'button') el.type = 'button';
  el.textContent = text;
  el.className = cls;
  chat.append(el);
  return el;
};
const ask = (question) => {
  const { text, source, next } = ANSWERS[question];
  chat.querySelectorAll('button').forEach((b) => b.remove());
  add('p', question, 'is-me');
  const wait = add('p', '질문을 확인하고 있어요', 'is-wait');
  chatBtn.disabled = true;
  setTimeout(() => { wait.textContent = '필요한 정보를 찾고 있어요'; }, 900);
  setTimeout(() => {
    wait.remove();
    add('p', text);
    add('button', source).addEventListener('click', () => { chatNote.textContent = `실제 서비스에서는 "${source}"를 누르면 그 화면으로 이동합니다.`; });
    if (next) add('button', next, 'is-ask').addEventListener('click', () => ask(next));
    chatBtn.disabled = false;
    chatBtn.textContent = '처음으로 되돌리기';
  }, 1900);
};
chatBtn.addEventListener('click', () => {
  if (!chat.children.length) return ask(firstQuestion);
  chat.replaceChildren();
  chatBtn.textContent = firstQuestion;
  chatNote.textContent = chatNoteText;
});
