// Run with node tests/gestures.cjs. Drive the real frame loop without a camera.
const vm = require('node:vm');
const assert = require('node:assert/strict');
const source = require('node:fs').readFileSync('frontend/app.js','utf8')
  .replace(/^import[^;]+;/, '').split('init().catch')[0];
let now = 1000, pose = 'neutral', x = 0, fail = false;
const sent = [];
const video = {readyState: 2, style:{}, getContext: () => new Proxy({}, {get: () => () => {}})};
const env = {
  setTimeout: () => 1, clearTimeout: () => {},
  document: {getElementById: () => video},
  requestAnimationFrame() {}, performance: {now: () => now}, AbortSignal,
  tracker: {detectForVideo: () => ({landmarks:[Array(21).fill({x,y:0,z:0})]})},
  fetch: async (url, opts) => {
    if (url === '/predict') return {ok:true,json:()=>({gesture:pose,confidence:.95})};
    sent.push(JSON.parse(opts.body).gesture);
    return {ok:!fail,json:async()=>({status:'ok',detail:'failed'})};
  }
};
vm.runInNewContext(source + '\nhandLandmarker = tracker;', env);
async function frames(count) {
  for(let i=0;i<count;i++) {
    now += 100;
    env.processFrame();
    await new Promise(resolve=>setImmediate(resolve));
  }
}
(async()=>{
  for(const name of ['open_palm','pinch','two_fingers','thumbs_up']) {
    pose=name;
    await frames(20);
    assert.equal(sent.at(-1),name);
    pose='neutral';
    await frames(10);
  }
  x=.2;
  await frames(10);
  assert.deepEqual(sent,['open_palm','pinch','two_fingers','thumbs_up','swipe_left']);
  fail=true;
  pose='open_palm';
  await frames(10);
  fail=false;
  pose='neutral';
  await frames(25);
  pose='open_palm';
  await frames(15);
  assert.deepEqual(sent.slice(5),['open_palm','open_palm']);
  console.log('All gestures and recovery passed');
})();
