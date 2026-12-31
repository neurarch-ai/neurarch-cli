// The CLI's engine bundle. weights-diff is here and not in hfInspect.ts because
// k8sAdmission imports hfInspect, and the selfhost image copies only what that
// bundle needs: an export there breaks the image build, not any local gate.
export * from './hfInspect';
export { weightsDiff, renderWeightsDiffText } from './weightsDiff';
export { robotCheck, renderRobotCheckText } from './robotCheck';
export { checkParity, checkRevision, renderConformanceText } from '../src/utils/templateConformance';
