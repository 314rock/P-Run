import type {
    AutoTuneMode, AutoTuneResult, CalibrationCandidate, RuntimeCapabilities, SimdBuild, ThreadCount,
} from "./p-run.mjs";

export {
    AUTO_CACHE_PREFIX, DEFAULT_CALIBRATION_BUDGET_MS, RUNTIME_VERSION, clearAutoCache, detectCapabilities,
} from "./p-run.mjs";

export const PROBE_VERSION: number;
export const TARGET_SINGLE_RUN_MS: number;
export const PROBE_DISPATCHES: number;
export const THREAD_HYSTERESIS: number;
export const SIMD_HYSTERESIS: number;

interface RuntimeSelection {
    simd: SimdBuild;
    threads: ThreadCount;
    reason: string;
}

interface CachedDecision extends RuntimeSelection {
    runtimeVersion: string;
    probeVersion: number;
    measuredAt: number;
    candidates: CalibrationCandidate[];
}

interface RuntimeSelectionOptions {
    capabilities?: RuntimeCapabilities;
    availableBuilds?: Partial<Record<SimdBuild | `${SimdBuild}-threads`, boolean>>;
    requestedSimd?: SimdBuild | "auto";
    requestedThreads?: ThreadCount | "auto";
}

interface ProbeWorkerOptions {
    module: WebAssembly.Module;
    memory: WebAssembly.Memory;
    helperCount: number;
    timeoutMs: number;
    signal: AbortSignal | null;
}

export function supportsSharedWasmMemory(): boolean;
export function maxSafeThreadsForCapabilities(capabilities?: RuntimeCapabilities | null): ThreadCount;
export function buildProbeModuleBytes(options?: { relaxedSimd?: boolean; shared?: boolean }): Uint8Array;
export function getAutoCacheKey(options?: {
    runtimeVersion?: string;
    modelId?: string;
    capabilities?: RuntimeCapabilities;
}): string;
export function readCachedDecision(cacheKey: string, storage?: Storage | null): CachedDecision | null;
export function writeCachedDecision(
    cacheKey: string,
    decision: Pick<RuntimeSelection, "simd" | "threads"> & Partial<Pick<CachedDecision, "reason" | "candidates">>,
    storage?: Storage | null,
): boolean;
export function chooseBestCandidate(
    measurements: readonly (Pick<CalibrationCandidate, "simd" | "threads" | "ms"> | null)[] | null,
    options?: RuntimeSelectionOptions & { threadHysteresis?: number; simdHysteresis?: number },
): RuntimeSelection;
export function calibrateRuntime(
    options?: RuntimeSelectionOptions & {
        modelId?: string;
        budgetMs?: number;
        cacheMode?: AutoTuneMode;
        cachedDecision?: CachedDecision | null;
        helperSpawner?: {
            spawnProbe(options: ProbeWorkerOptions): Promise<number | null>;
            releaseProbe?(token: number): Promise<void>;
        } | null;
        storage?: Storage | null;
        signal?: AbortSignal | null;
    },
): Promise<AutoTuneResult>;
