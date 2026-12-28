'use strict';
// Estimated elapsed time within logged sessions; excludes gaps between sessions.
function trainingElapsed(sessions, time) {
  let total=0;
  for(const session of sessions){
    if(time<session.time)break;
    total+=Math.max(0,Math.min(time,session.end)-session.time);
    if(time<=session.end)break;
  }
  return total;
}
// The time shown on the card must age even with automatic refresh disabled.
function freshSpeed(snapshot, now, failed) {
  const age = now - snapshot.trainer_updated;
  const heartbeat = snapshot.heartbeat_age + Math.max(0, now - snapshot.generated_at);
  if (failed || !snapshot.live || !Number.isFinite(snapshot.trainer_updated) ||
      !Number.isFinite(snapshot.heartbeat_age) || age < -5 || age > 90 || heartbeat > 90) return null;
  return snapshot.speed;
}
if(typeof module!=='undefined' && module.exports)module.exports={trainingElapsed,freshSpeed};
