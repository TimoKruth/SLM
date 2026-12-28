const assert = require('node:assert/strict');
const {test}=require('node:test');
const {trainingElapsed}=require('../training_dashboard/time_axis.js');
test('continuous time removes a two-day pause and preserves within-session timing',()=>{
  const sessions=[{time:100,end:200},{time:173000,end:173100}];
  assert.equal(trainingElapsed(sessions,150),50);
  assert.equal(trainingElapsed(sessions,200),100);
  assert.equal(trainingElapsed(sessions,173000),100);
  assert.equal(trainingElapsed(sessions,173050),150);
  assert.equal(trainingElapsed(sessions,174000),200);
});
test('current-session time can begin at zero without changing original timestamps',()=>{
  const sessions=[{time:100,end:200},{time:300,end:400}];
  const before=JSON.stringify(sessions);
  assert.equal(trainingElapsed(sessions,350)-trainingElapsed(sessions,300),50);
  assert.equal(JSON.stringify(sessions),before);
  assert.equal(trainingElapsed([],10),0);
});
test('speed expires between polls, on disconnect and on stale heartbeat',()=>{
  const {freshSpeed}=require('../training_dashboard/time_axis.js');
  const snapshot = {live:true, speed:123, trainer_updated:50, heartbeat_age:5, generated_at:100};
  assert.equal(freshSpeed(snapshot,100,false),123);
  assert.equal(freshSpeed(snapshot,141,false),null);
  assert.equal(freshSpeed(snapshot,100,true),null);
  assert.equal(freshSpeed({...snapshot,heartbeat_age:89},102,false),null);
  assert.equal(freshSpeed({...snapshot,trainer_updated:200},100,false),null);
});
