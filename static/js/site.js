const byId = id => document.getElementById(id);
const page = document.body.dataset.page;
const copy = {
  noModel: ['Aucun modèle entraîné', 'لا يوجد نموذج مدرّب', 'ما كاين حتى موديل مدرّب'],
  noData: ['Aucun échantillon indexé.', 'لا توجد عينات مفهرسة.', 'ما كايناش عينات فالفهرس.'],
  noMetrics: ['Aucune évaluation disponible.', 'لا توجد نتائج تقييم.', 'ما كاين حتى تقييم.'],
  ready: ['Service disponible', 'الخدمة متاحة', 'الخدمة خدامة'],
  offline: ['Service indisponible', 'الخدمة غير متاحة', 'الخدمة ما خداماش'],
  unknown: ['Unknown sign', 'إشارة غير معروفة', 'إشارة ما معروفةش'],
  noSign: ['Aucun signe détecté', 'لم تُكتشف إشارة', 'ما تشدات حتى إشارة'],
  insufficient: ['Capture trop courte', 'التسجيل قصير', 'التسجيل قصير بزاف'],
  saved: ['Vidéo conservée. Importez les annotations pour l’ajouter au manifeste.', 'حُفظ الفيديو. استورد التعليقات لإضافته إلى الفهرس.', 'تسجّل الفيديو. استورد الوسوم باش تزيدو للفهرس.'],
  captured: ['Capture prête à enregistrer.', 'التسجيل جاهز للحفظ.', 'التسجيل واجد للحفظ.'],
  consentFirst: ['Confirmez le consentement avant de capturer.', 'وافق قبل بدء التسجيل.', 'وافق قبل ما تبدا تسجل.'],
  cameraUnavailable: ['Caméra indisponible. Vérifiez les autorisations ou chargez une vidéo.', 'الكاميرا غير متاحة. تحقق من الأذونات أو ارفع فيديو.', 'الكاميرا ما خداماش. شوف الإذن ولا طلّع فيديو.'],
  chooseFile: ['Choisissez une vidéo.', 'اختر فيديو.', 'ختار فيديو.'],
  running: ['Analyse en cours…', 'جارٍ التحليل…', 'كنحللو…'],
  sequence: ['Séquence reconnue', 'تسلسل الإشارات', 'سلسلة الإشارات'],
  resume: ['Reprendre', 'استئناف', 'كمّل'],
};
const translations = {
  subtitle: ['الرؤية الحاسوبية', 'الرؤية بالحاسوب'], dashboard: ['لوحة التحكم', 'لوحة التتبع'],
  live: ['التعرّف على الإشارات', 'التعرّف على الإشارات'], lab: ['مختبر الرؤية', 'مختبر الرؤية'],
  dataset: ['مجموعات البيانات', 'مجموعات البيانات'], evaluation: ['التقييم', 'التقييم'],
  connecting: ['جارٍ الاتصال…', 'كنتصّلو…'], workspace: ['مساحة العمل', 'فضاء الخدمة'], language: ['اللغة', 'اللغة'],
  hero: ['التعرّف على الإشارات المغربية من الحركات المصوّرة.', 'تعرّف على الإشارات المغربية من الفيديو.'],
  openLive: ['افتح التعرّف', 'حلّ التعرّف'], activeModel: ['النموذج النشط', 'الموديل الخدّام'],
  videos: ['الفيديوهات المفهرسة', 'الفيديوهات فالفهرس'], signs: ['الإشارات المتاحة', 'الإشارات اللي كاينة'],
  liveIntro: ['التقط إشارة واحدة أو حلّل فيديو.', 'سجّل إشارة وحدة ولا حلّل فيديو.'],
  labIntro: ['قارن مراحل المعالجة للصورة نفسها.', 'قارن طرق المعالجة فنفس الصورة.'],
  camera: ['الكاميرا', 'الكاميرا'], defaultCamera: ['الكاميرا الافتراضية', 'الكاميرا الأصلية'],
  resolution: ['الدقة', 'الدقة'], start: ['ابدأ', 'بدا'], pause: ['إيقاف مؤقت', 'وقّف شوية'], stop: ['إيقاف', 'حبس'],
  loadVideo: ['رفع فيديو', 'طلّع فيديو'], preview: ['معاينة', 'معاينة'], waitingCamera: ['الكاميرا متوقفة.', 'الكاميرا واقفة.'],
  record: ['التقط إشارة', 'سجّل إشارة'], classify: ['صنّف الإشارة', 'صنّف الإشارة'], automatic: ['تلقائي', 'أوتوماتيكي'],
  flow: ['التدفق البصري', 'التدفق البصري'], videoMode: ['وضع الفيديو', 'نوع الفيديو'],
  isolated: ['إشارة واحدة', 'إشارة وحدة'], continuous: ['تسلسل متصل', 'سلسلة متواصلة'], analyze: ['حلّل الفيديو', 'حلّل الفيديو'],
  currentSign: ['الإشارة المكتشفة', 'الإشارة اللي تشدات'], confidence: ['الثقة', 'الثقة'],
  latency: ['زمن الاستجابة', 'وقت الجواب'], top: ['أبرز التوقعات', 'أقرب التوقعات'],
  history: ['السجل', 'السجل'], clear: ['مسح', 'مسح'], copy: ['نسخ النص', 'نسخ النص'],
  filter: ['المرشح', 'الفلتر'], kernel: ['النواة', 'النواة'], segmentation: ['التجزئة', 'التجزئة'],
  threshold: ['العتبة', 'العتبة'], morphology: ['المعالجة الشكلية', 'المعالجة الشكلية'], edges: ['الحواف', 'الحواف'],
  original: ['الأصل', 'الأصل'], gray: ['درجات الرمادي', 'درجات الرمادي'], histogram: ['المدرج التكراري', 'المدرج التكراري'],
  angle: ['الدوران (°)', 'الدوران (°)'], interpolation: ['الاستيفاء', 'الاستيفاء'],
  filtered: ['الصورة المرشّحة', 'الصورة مفلترة'], mask: ['القناع', 'القناع'], contours: ['المحيط والمسارات', 'المحيط والمسارات'],
  motion: ['قناع الحركة', 'قناع الحركة'], features: ['الخصائص المستخرجة', 'الخصائص اللي تخرجو'],
  datasetIntro: ['اطّلع على الفهرس وسجّل عينات مصنّفة بموافقة المشاركين.', 'شوف الفهرس وسجّل عينات موسومة بالموافقة.'],
  distribution: ['توزيع الفئات', 'توزيع الفئات'], newSample: ['عينة جديدة', 'عينة جديدة'],
  signId: ['رمز الإشارة', 'كود الإشارة'], gloss: ['وسم الإشارة', 'وسم الإشارة'],
  arabic: ['التسمية العربية', 'الاسم بالعربية'], darija: ['التسمية بالدارجة', 'الاسم بالدارجة'],
  signer: ['معرّف المؤشّر', 'معرّف اللي دار الإشارة'], condition: ['ظرف التسجيل', 'ظرف التسجيل'],
  consent: ['أوافق على حفظ هذا الفيديو.', 'كنوافق يتسجّل هاد الفيديو.'], save: ['احفظ', 'سجّل'],
  evaluationIntro: ['قارن النتائج المحسوبة على بيانات الاختبار.', 'قارن النتائج ديال الاختبار.'],
};
document.querySelectorAll('[data-i]').forEach(node => {
  copy[node.dataset.i] ??= [node.textContent, ...(translations[node.dataset.i] ?? [node.textContent, node.textContent])];
});

function locale() { return byId('locale').value; }
function t(key) { return copy[key]?.[['fr', 'ar', 'ary'].indexOf(locale())] ?? key; }
function label(sign) {
  return (locale() === 'ar' ? sign.arabic_label : locale() === 'ary' ? sign.darija_label : sign.gloss) || sign.gloss || sign.sign_id;
}
const percent = number => typeof number === 'number' ? new Intl.NumberFormat(locale() === 'ary' ? 'ar-MA' : locale(),
  {style: 'percent', maximumFractionDigits: 1}).format(number) : '—';
function element(tag, value, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  return node;
}
function row(key, value) {
  const line = element('div', undefined, 'line');
  const name = element('span', key);
  name.dir = 'auto';
  line.append(name, element('strong', value));
  return line;
}
function empty(node, key) { node.replaceChildren(element('p', t(key), 'muted')); }
async function api(path, options) {
  const response = await fetch('/api/' + path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || response.statusText);
  return value;
}
function post(path, dict) {
  const body = new FormData();
  for (const [key, value] of Object.entries(dict)) body.set(key, value);
  return api(path, {method: 'POST', body});
}
const error = byId('error');
function alertError(err) {
  error.hidden = !err;
  error.textContent = err?.message ?? '';
}
function run(fn) {
  return (...args) => {
    alertError();
    Promise.resolve().then(() => fn(...args)).catch(alertError);
  };
}

let view;
let online = false;
byId('locale').value = ['fr', 'ar', 'ary'].includes(localStorage.getItem('darija-language'))
  ? localStorage.getItem('darija-language') : 'fr';
function translate() {
  const lang = locale();
  document.documentElement.lang = lang === 'ary' ? 'ar-MA' : lang;
  document.documentElement.dir = lang === 'fr' ? 'ltr' : 'rtl';
  document.querySelectorAll('[data-i]').forEach(node => { node.textContent = t(node.dataset.i); });
  byId('system-status').textContent = t(online ? 'ready' : 'offline');
  view?.();
}
byId('locale').addEventListener('change', () => {
  localStorage.setItem('darija-language', locale());
  translate();
});
api('health').then(() => { online = true; translate(); }).catch(() => translate());
translate();

function drawGesture() {
  const canvas = byId('gesture-art');
  const c = canvas.getContext('2d');
  c.strokeStyle = '#badbd0';
  c.lineWidth = 1;
  for (let i = 20; i < 380; i += 22) {
    c.beginPath(); c.moveTo(i, 14); c.lineTo(i, 206); c.stroke();
  }
  for (let i = 14; i <= 206; i += 24) {
    c.beginPath(); c.moveTo(20, i); c.lineTo(362, i); c.stroke();
  }
  const points = [[178,190],[153,150],[121,133],[109,110],[103,82],[155,112],[145,77],[139,48],[134,24],
    [180,94],[176,60],[172,35],[168,14],[204,96],[208,66],[209,45],[207,27],[225,114],[237,91],[243,72],[247,52]];
  c.strokeStyle = '#147b65'; c.lineWidth = 2.4;
  for (const chain of [[0,1,2,3,4], [0,5,6,7,8], [0,9,10,11,12], [0,13,14,15,16], [0,17,18,19,20], [5,9,13,17]]) {
    c.beginPath(); chain.forEach((i, j) => c[j ? 'lineTo' : 'moveTo'](...points[i])); c.stroke();
  }
  c.fillStyle = '#299d82';
  for (const point of points) { c.beginPath(); c.arc(...point, 3.5, 0, 2 * Math.PI); c.fill(); }
  c.setLineDash([5, 5]); c.beginPath(); c.moveTo(235, 173); c.bezierCurveTo(306, 170, 286, 112, 331, 82); c.stroke();
  c.setLineDash([]); c.beginPath(); c.moveTo(318, 84); c.lineTo(331, 82); c.lineTo(330, 96); c.stroke();
}

if (page === 'dashboard') {
  drawGesture();
  run(async () => {
    const [models, data, classes, measured] = await Promise.all(['models', 'dataset', 'classes', 'metrics'].map(path => api(path)));
    view = () => {
      byId('active-model').textContent = models.active ?? t('noModel');
      byId('video-count').textContent = data.videos;
      byId('sign-count').textContent = classes.classes.length;
      const catalog = byId('class-list');
      if (!classes.classes.length) empty(catalog, 'noData');
      else catalog.replaceChildren(...classes.classes.map(sign => row(label(sign), sign.sign_id)));
      const results = byId('dashboard-metrics');
      if (!measured.metrics.length) empty(results, 'noMetrics');
      else results.replaceChildren(...measured.metrics.map(metric => row(metric.version, percent(metric.f1_macro) + ' F1')));
    };
    view();
  })();
}

if (page === 'evaluation') {
  run(async () => {
    const {metrics} = await api('metrics');
    view = () => {
      const list = byId('metric-results');
      if (!metrics.length) return empty(list, 'noMetrics');
      list.replaceChildren();
      for (const metric of metrics) {
        const card = element('section', undefined, 'card result-card');
        card.append(element('h2', metric.version),
          row('Accuracy', percent(metric.accuracy)), row('Balanced accuracy', percent(metric.balanced_accuracy)),
          row('Macro F1', percent(metric.f1_macro)), row('Precision', percent(metric.precision_macro)),
          row('Recall', percent(metric.recall_macro)), row('Top ' + metric.top_k, percent(metric.top_3_accuracy)),
          row('FPS', metric.sampled_frames_per_second.toFixed(1)), row(t('latency'), metric.latency_ms.toFixed(1) + ' ms'));
        const images = element('div', undefined, 'chart-grid');
        const prefix = '/api/metrics/' + encodeURIComponent(metric.version) + '/';
        for (const file of ['confusion.png', 'curves.png']) {
          const image = element('img', undefined, 'chart');
          image.src = prefix + file; image.alt = file;
          image.addEventListener('error', () => image.remove(), {once: true});
          images.append(image);
        }
        card.append(images);
        for (const file of ['classification.csv', 'robustness.csv', 'metrics.csv']) {
          const link = element('a', file, 'button'); link.href = prefix + file; card.append(link, ' ');
        }
        list.append(card);
      }
    };
    view();
  })();
}

function drawHistogram(values) {
  const canvas = byId('histogram');
  const context = canvas.getContext('2d');
  const max = Math.max(...values, 1);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#76dac0';
  values.forEach((value, i) => {
    const height = (value / max) * canvas.height;
    context.fillRect(i, canvas.height - height, 1, height);
  });
}

if (['live', 'lab'].includes(page)) {
  const live = page === 'live';
  const route = live ? 'predict' : 'preprocess';
  const video = byId('source');
  const canvas = element('canvas');
  let stream, url, playing = false, generation = 0, requestQueue = Promise.resolve(), prediction = null;
  let history = [];

  function queued(path, fields) {
    const next = requestQueue.then(() => post(path, fields));
    requestQueue = next.catch(() => {});
    return next;
  }
  function showHistory() {
    byId('history-list').replaceChildren(...history.map(item => {
      const entry = element('li', label(item) + ' · ' + item.start_timestamp.toFixed(2) + ' s');
      entry.dir = 'auto';
      return entry;
    }));
  }
  function showPrediction(outcome) {
    if (outcome) prediction = outcome;
    if (prediction) {
      const names = {untrained: 'noModel', unknown: 'unknown', no_sign: 'noSign',
        insufficient_frames: 'insufficient', recognized_sequence: 'sequence'};
      byId('recognized').textContent = prediction.status === 'recognized' ? label(prediction) :
        t(names[prediction.status] ?? '—');
      byId('confidence').textContent = percent(prediction.confidence);
      byId('latency').textContent = prediction.inference_ms === undefined ? '—' : prediction.inference_ms.toFixed(1) + ' ms';
      byId('predictions').replaceChildren(...prediction.top_predictions.map(item => element('li', label(item) + ' · ' + percent(item.confidence))));
    }
    showHistory();
  }
  async function refreshHistory() {
    ({history} = await api('history')); showHistory();
  }
  if (live) {
    view = () => showPrediction();
    run(refreshHistory)();
  }

  async function showLive(response) {
    byId('phase').textContent = response.phase;
    if (response.fps !== undefined) byId('fps').textContent = response.fps;
    if (response.frame) {
      byId('live-frame').src = response.frame;
      byId('live-frame').hidden = false;
      byId('screen-empty').hidden = true;
    }
    if (response.prediction && response.prediction.status !== 'suppressed') {
      showPrediction(response.prediction);
      if (response.prediction.status === 'recognized') await refreshHistory();
    }
  }

  function showLab(response) {
    for (const [name, value] of Object.entries(response.views)) {
      if (name === 'histogram') drawHistogram(value);
      else { const image = byId('view-' + name); image.src = value; image.hidden = false; }
    }
    byId('features').textContent = JSON.stringify({motion: response.motion, regions: response.regions,
      vector: response.features.map(value => Number(value.toFixed(3)))}, null, 2);
  }
  async function tick(token) {
    if (token !== generation || !playing || video.ended) return;
    const started = performance.now();
    if (video.readyState >= 2 && video.videoWidth) {
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      canvas.width = Math.round(video.videoWidth * scale);
      canvas.height = Math.round(video.videoHeight * scale);
      canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
      const frame = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', .74));
      if (token !== generation || !playing || !frame) return;
      const options = live ? {flow: byId('flow-toggle').checked ? '1' : '0'} :
        Object.fromEntries(['filter', 'kernel', 'segmentation', 'threshold', 'morphology', 'edges',
          'angle', 'dx', 'dy', 'interpolation'].map(key => [key, byId(key).value]));
      if (!live && url) options.timestamp = video.currentTime;
      try {
        const response = await queued(route, {frame, ...options});
        if (token === generation && playing) await (live ? showLive(response) : showLab(response));
      } catch (err) { alertError(err); }
    }
    const fps = Math.min(30, Math.max(2, Number(byId('target-fps').value) || 15));
    setTimeout(() => tick(token).catch(alertError), Math.max(0, 1000 / fps - (performance.now() - started)));
  }

  function release() {
    generation++; playing = false; video.pause();
    stream?.getTracks().forEach(track => track.stop());
    stream = undefined;
    video.srcObject = null;
    video.removeAttribute('src');
    if (url) URL.revokeObjectURL(url);
    url = undefined;
  }
  async function start() {
    await queued(route, {action: 'reset'});
    await video.play();
    byId('pause').textContent = t('pause');
    playing = true;
    await tick(++generation);
  }
  byId('start').addEventListener('click', run(async () => {
    release();
    if (!navigator.mediaDevices?.getUserMedia) throw new Error(t('cameraUnavailable'));
    const [width, height] = byId('resolution').value.split('x').map(Number);
    const frameRate = Math.min(30, Math.max(2, Number(byId('target-fps').value) || 15));
    const deviceId = byId('camera').value;
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio: false,
        video: {width: {ideal: width}, height: {ideal: height}, frameRate: {ideal: frameRate},
          ...(deviceId ? {deviceId: {exact: deviceId}} : {})}});
    } catch { throw new Error(t('cameraUnavailable')); }
    video.srcObject = stream;
    const devices = await navigator.mediaDevices.enumerateDevices();
    const choices = devices.filter(item => item.kind === 'videoinput');
    byId('camera').replaceChildren(new Option(t('defaultCamera'), ''), ...choices.map((item, index) =>
      new Option(item.label || t('camera') + ' ' + (index + 1), item.deviceId)));
    byId('camera').value = deviceId;
    await start();
  }));
  byId('stop').addEventListener('click', run(async () => {
    release(); await queued(route, {action: 'reset'});
    byId('pause').textContent = t('pause');
    if (live) {
      byId('live-frame').hidden = true; byId('screen-empty').hidden = false;
      byId('phase').textContent = 'IDLE'; byId('fps').textContent = '—';
    }
  }));
  byId('pause').addEventListener('click', run(async () => {
    if (!video.srcObject && !url) return;
    if (playing) {
      playing = false; generation++; video.pause();
      byId('pause').textContent = t('resume');
    } else await start();
  }));
  byId('video-file').addEventListener('change', run(async () => {
    const file = byId('video-file').files[0];
    if (!file || live) return;
    release(); url = URL.createObjectURL(file); video.src = url;
    try { await start(); } catch { throw new Error('Format de lecture incompatible avec ce navigateur. Essayez MP4 ou WebM.'); }
  }));
  if (live) {
    for (const [id, action] of [['manual', 'manual'], ['finish', 'finish'], ['automatic', 'auto']]) {
      byId(id).addEventListener('click', run(async () => showLive(await queued('predict', {action}))));
    }
    byId('analyze-video').addEventListener('click', run(async () => {
      const file = byId('video-file').files[0];
      if (!file) throw new Error(t('chooseFile'));
      byId('analyze-video').disabled = true; byId('recognized').textContent = t('running');
      try {
        if (playing) { release(); await queued(route, {action: 'reset'}); }
        const data = await post('predict-video', {video: file, mode: byId('video-mode').value});
        showPrediction(data);
        await refreshHistory();
      } finally { byId('analyze-video').disabled = false; }
    }));
    byId('clear').addEventListener('click', run(async () => {
      ({history} = await api('history', {method: 'DELETE'})); showHistory();
    }));
    byId('copy').addEventListener('click', run(async () => {
      await navigator.clipboard.writeText(history.map(label).join(' '));
    }));
  }
  window.addEventListener('pagehide', release);
}

if (page === 'dataset') {
  const form = byId('sample-form');
  const status = byId('sample-status');
  let recorder, input, captured, timer;
  function release() {
    input?.getTracks().forEach(track => track.stop());
    input = undefined;
    byId('sample-preview').srcObject = null;
    byId('sample-preview').hidden = true;
    clearTimeout(timer);
  }
  function stopRecording() { if (recorder?.state === 'recording') recorder.stop(); }
  byId('sample-start').addEventListener('click', run(async () => {
    if (!form.elements.consent.checked) throw new Error(t('consentFirst'));
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) throw new Error(t('cameraUnavailable'));
    if (recorder?.state === 'recording') return;
    captured = undefined;
    try {
      input = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
      const preview = byId('sample-preview');
      preview.srcObject = input; preview.hidden = false; await preview.play();
      const mime = ['video/webm;codecs=vp8', 'video/mp4', 'video/webm'].find(type => MediaRecorder.isTypeSupported(type));
      recorder = new MediaRecorder(input, mime ? {mimeType: mime} : {});
      const chunks = [];
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onstop = () => {
        const type = recorder.mimeType;
        captured = new File(chunks, type.includes('mp4') ? 'capture.mp4' : 'capture.webm', {type});
        status.textContent = t('captured'); release();
      };
      recorder.start();
      timer = setTimeout(stopRecording, 20_000);
    } catch (err) { release(); throw err; }
  }));
  byId('sample-stop').addEventListener('click', stopRecording);
  form.elements.video.addEventListener('change', () => { captured = undefined; });
  form.addEventListener('submit', event => {
    event.preventDefault();
    run(async () => {
      if (recorder?.state === 'recording') throw new Error(t('running'));
      const body = new FormData(form);
      const video = captured ?? form.elements.video.files[0];
      if (!video) throw new Error(t('chooseFile'));
      body.set('video', video);
      const button = form.querySelector('[type=submit]');
      button.disabled = true;
      try {
        await api('record-sample', {method: 'POST', body});
        status.textContent = t('saved'); captured = undefined; form.reset();
      } finally { button.disabled = false; }
    })();
  });
  window.addEventListener('pagehide', release);

  run(async () => {
    const dataset = await api('dataset');
    view = () => {
      const dist = byId('distribution');
      const samples = byId('sample-list');
      if (!dataset.videos) { empty(dist, 'noData'); empty(samples, 'noData'); return; }
      const entries = Object.entries(dataset.counts);
      const max = Math.max(...entries.map(([, count]) => count));
      dist.replaceChildren(...entries.map(([sign, count]) => {
        const group = element('div');
        const bar = element('div', undefined, 'bar'), width = element('span');
        width.style.width = (count / max * 100) + '%';
        bar.append(width); group.append(row(sign, count), bar); return group;
      }));
      samples.replaceChildren(...dataset.samples.map(sample => {
        const item = row(sample.gloss, sample.split);
        const watch = element('button', '▶');
        watch.type = 'button'; watch.setAttribute('aria-label', t('preview') + ' ' + sample.gloss);
        watch.addEventListener('click', () => {
          const preview = byId('dataset-preview');
          const fallback = byId('dataset-fallback');
          const path = '/api/dataset/' + encodeURIComponent(sample.video_id);
          fallback.hidden = true;
          fallback.removeAttribute('src');
          preview.onerror = () => {
            preview.hidden = true;
            fallback.src = path + '/preview';
            fallback.hidden = false;
          };
          preview.hidden = false;
          preview.src = path;
        });
        item.append(watch); return item;
      }));
    };
    view();
  })();
}
