const el = id => document.getElementById(id);
const video = el('webcam'), canvas = el('hand-overlay'), ctx = canvas.getContext('2d');
let stream = null, recognizer = null, modelPromise = null, frameId = null, lastFrame = -1, lastTick = 0, speech = null, opening = false, cameraRequest = 0;
const connections = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const gestureNames = {Pointing_Up:'검지 가리키기',Open_Palm:'손바닥 펴기',Closed_Fist:'주먹',Thumb_Up:'엄지 올리기',Thumb_Down:'엄지 내리기',Victory:'브이',ILoveYou:'손 펼치기'};
async function loadHands() {
  if (!modelPromise) modelPromise = (async () => {
    const {FilesetResolver, GestureRecognizer} = await import('./vendor/vision_bundle.mjs');
    const files = await FilesetResolver.forVisionTasks('./vendor/wasm');
    recognizer = await GestureRecognizer.createFromOptions(files, {baseOptions:{modelAssetPath:'./vendor/gesture_recognizer.task'},runningMode:'VIDEO',numHands:1});
    return recognizer;
  })().catch(error => {modelPromise = null; throw error;});
  return modelPromise;
}
function paintHands(now) {
  if (!stream) return;
  frameId = requestAnimationFrame(paintHands);
  if (!recognizer || video.readyState < 2 || video.currentTime === lastFrame || now-lastTick < 80) return;
  lastTick=now; lastFrame=video.currentTime;
  canvas.width=video.videoWidth; canvas.height=video.videoHeight;
  try {
    const result=recognizer.recognizeForVideo(video, now);
    const hand=result.landmarks[0];
    if (!hand) {el('hand-status').textContent='손짓 · 손을 화면에 보여 주세요'; return;}
    ctx.strokeStyle='#c7f394';ctx.lineWidth=3;ctx.fillStyle='#ff7747';
    for (const [a,b] of connections) {ctx.beginPath();ctx.moveTo(hand[a].x*canvas.width,hand[a].y*canvas.height);ctx.lineTo(hand[b].x*canvas.width,hand[b].y*canvas.height);ctx.stroke();}
    for (const p of hand) {ctx.beginPath();ctx.arc(p.x*canvas.width,p.y*canvas.height,4,0,Math.PI*2);ctx.fill();}
    ctx.beginPath();ctx.arc(hand[8].x*canvas.width,hand[8].y*canvas.height,14,0,Math.PI*2);ctx.strokeStyle='#ff7747';ctx.stroke();
    const category=result.gestures[0]?.[0];
    el('hand-status').textContent='손짓 · '+(category?.score>=0.55 && gestureNames[category.categoryName] || '손끝 추적 중');
  } catch(error) {el('hand-status').textContent='손짓 · 인식 오류';cancelAnimationFrame(frameId);}
}
function stopCamera() {
  cameraRequest++; opening=false;
  stream?.getTracks().forEach(track=>track.stop());stream=null;
  cancelAnimationFrame(frameId);video.srcObject=null;video.hidden=true;canvas.hidden=true;
  el('camera-empty').hidden=false;el('camera-state').textContent='카메라 꺼짐';
  el('camera-on').disabled=false;el('camera-off').disabled=true;el('hand-status').textContent='손짓 · 카메라 연결 대기';
}
el('camera-on').onclick=async()=>{
  if(opening||stream)return; opening=true;el('camera-on').disabled=true;
  const request=++cameraRequest;
  el('camera-off').disabled=false;
  el('camera-message').textContent='카메라 사용을 허용해 주세요. 연결을 취소하려면 카메라 끄기를 누르세요.';
  try {
    if(!navigator.mediaDevices?.getUserMedia)throw Error('이 브라우저에서 카메라를 열 수 없습니다. Chrome 또는 Edge로 로컬 앱을 열어 주세요.');
    const opened=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
    if(request!==cameraRequest){opened.getTracks().forEach(track=>track.stop());return;}
    stream=opened;
    video.srcObject=stream;video.hidden=false;await video.play();canvas.hidden=false;
    el('camera-empty').hidden=true;el('camera-off').disabled=false;el('camera-state').textContent='● 웹캠 연결됨';
    el('camera-message').textContent='장면을 확인하고 지시하세요. 대상과 동작은 옆의 작업 계획에서 선택할 수 있습니다.';
    el('hand-status').textContent='손짓 · 인식 모델 준비 중';lastFrame=-1;
    const thisStream=stream;
    loadHands().then(()=>{if(stream===thisStream){cancelAnimationFrame(frameId);frameId=requestAnimationFrame(paintHands);}}).catch(()=>{el('hand-status').textContent='손짓 · 모델 로딩 실패';});
    stream.getVideoTracks()[0].addEventListener('ended',()=>{if(stream===thisStream)stopCamera();});
  }catch(error){if(request!==cameraRequest)return;stopCamera();el('camera-message').textContent=({NotAllowedError:'카메라 사용 권한을 허용한 뒤 다시 켜 주세요.',NotFoundError:'연결된 웹캠이 없습니다. 웹캠을 연결한 뒤 다시 켜 주세요.',NotReadableError:'다른 앱이 카메라를 사용 중입니다. 해당 앱에서 카메라를 끈 뒤 다시 시도하세요.'})[error.name]||error.message;}
  finally{if(request===cameraRequest)opening=false;}
};
el('camera-off').onclick=stopCamera;
el('mirror').onchange=()=>{video.classList.toggle('mirrored',el('mirror').checked);canvas.classList.toggle('mirrored',el('mirror').checked);};
const Speech=window.SpeechRecognition||window.webkitSpeechRecognition;
if(!Speech){el('voice-start').disabled=true;el('voice-status').textContent='음성 · 이 브라우저에서 미지원';}
else{
  speech=new Speech();speech.lang='ko-KR';speech.interimResults=true;speech.continuous=false;
  let listening=false;
  speech.onstart=()=>{listening=true;el('voice-start').textContent='■ 듣기 종료';el('voice-status').textContent='음성 · 듣고 있어요';};
  speech.onresult=event=>{el('command').value=Array.from(event.results).map(r=>r[0].transcript).join(' ');el('voice-status').textContent=event.results[event.results.length-1].isFinal?'음성 · 지시 인식 완료':'음성 · 듣고 있어요';};
  speech.onerror=event=>{el('voice-status').textContent='음성 · '+(({ 'not-allowed':'마이크 권한을 허용해 주세요','no-speech':'음성이 들리지 않았어요',network:'인식 서비스 연결 실패','service-not-allowed':'이 브라우저의 음성 서비스를 사용할 수 없어요','audio-capture':'마이크를 확인해 주세요'})[event.error]||'인식 오류');};
  speech.onend=()=>{listening=false;el('voice-start').textContent='● 음성으로 지시';if(el('voice-status').textContent==='음성 · 듣고 있어요')el('voice-status').textContent='음성 · 입력 종료';};
  el('voice-start').onclick=()=>{try{listening?speech.stop():speech.start();}catch{el('voice-status').textContent='음성 · 잠시 뒤 다시 시도해 주세요';}};
}
el('apply-command').onclick=()=>{
  const text=el('command').value.trim();
  if(!text){el('command-feedback').textContent='음성으로 지시하거나 문장을 입력해 주세요.';return;}
  const left=text.search(/왼쪽|왼편/),right=text.search(/오른쪽|오른편/);
  let first=null;
  if(left>=0&&right<0)first='left';else if(right>=0&&left<0)first='right';
  else if(left>=0&&right>=0){const match=text.match(/(왼쪽|왼편|오른쪽|오른편)[^,.!?]{0,12}?먼저/);if(match)first=/왼/.test(match[1])?'left':'right';}
  const hasTray=/트레이/.test(text),negative=/트레이.*(말|빼|제외|취소|않|안\s*들)/.test(text);
  const lift=hasTray&&negative?false:hasTray&&/(들어|들기|들어올|올려)/.test(text)?true:undefined;
  if(!first&&lift===undefined){el('command-feedback').textContent='지시를 확인했어요. 가리킨 박스와 원하는 동작을 작업 계획에서 선택해 주세요.';return;}
  window.dispatchEvent(new CustomEvent('point-command',{detail:{first,lift}}));
  el('command-feedback').textContent='지시를 반영했어요. 선택된 동작과 순서를 확인해 주세요.';
};
window.addEventListener('pagehide',()=>{stopCamera();speech?.abort();});
loadHands().then(()=>{if(!stream)el('hand-status').textContent='손짓 · 모델 준비 완료';}).catch(()=>{el('hand-status').textContent='손짓 · 모델 로딩 실패';});
