/**
 * SIK TrackedHand joints → 21-landmark array in MediaPipe order.
 *
 * The mapping is the same as shared/joint_map.json and ml/joints.py
 * (lens/tests/parity.test.mjs checks that they agree). Extra SIK joints
 * (thumbToWrist, indexToWrist, middleToWrist, ringToWrist, pinkyToWrist) are dropped.
 *
 * Pure TypeScript: the Lens side passes a getter that reads a SIK keypoint's world position,
 * e.g. (name) => (hand as any)[name]?.position. Keypoint names come from SIK's TrackedHand;
 * verify them against the SIK version installed in your Lens Studio 5.23+ project.
 */
import { Vec3 } from "./Normalize";

export const SIK_JOINT_TO_MEDIAPIPE: { [sikName: string]: number } = {
  wrist: 0,
  thumbBaseJoint: 1,
  thumbKnuckle: 2,
  thumbMidJoint: 3,
  thumbTip: 4,
  indexKnuckle: 5,
  indexMidJoint: 6,
  indexUpperJoint: 7,
  indexTip: 8,
  middleKnuckle: 9,
  middleMidJoint: 10,
  middleUpperJoint: 11,
  middleTip: 12,
  ringKnuckle: 13,
  ringMidJoint: 14,
  ringUpperJoint: 15,
  ringTip: 16,
  pinkyKnuckle: 17,
  pinkyMidJoint: 18,
  pinkyUpperJoint: 19,
  pinkyTip: 20,
};

export const SIK_DROPPED_JOINTS = ["thumbToWrist", "indexToWrist", "middleToWrist", "ringToWrist", "pinkyToWrist"];

export type JointPositionGetter = (sikName: string) => { x: number; y: number; z: number } | null | undefined;

/** Returns 21 points in MediaPipe order, or null if any mapped joint is missing. */
export function sikToLandmarks(getPosition: JointPositionGetter): Vec3[] | null {
  const out: Vec3[] = new Array(21);
  for (const name in SIK_JOINT_TO_MEDIAPIPE) {
    const p = getPosition(name);
    if (!p) return null;
    out[SIK_JOINT_TO_MEDIAPIPE[name]] = [p.x, p.y, p.z];
  }
  return out;
}
