import { useState } from 'react';
import type { Model } from './api';

function useSamplingValue(name: string | undefined, initial: number | null, minimum: number, maximum: number, integer = false) {
  const [edit, setEdit] = useState<{ name: string | undefined; value: string }>();
  const manual = edit?.name === name ? edit?.value : undefined;
  const automatic = initial === null ? null : Math.min(Math.max(initial, minimum), maximum);
  const override = manual ? Number(manual) : undefined;
  return {
    value: manual ?? automatic ?? '',
    placeholder: automatic?.toString() ?? 'Auto',
    minimum, maximum,
    override,
    valid: override === undefined || (Number.isFinite(override) && (!integer || Number.isInteger(override))
      && override >= minimum && override <= maximum),
    setValue: (value: string) => setEdit({ name, value }),
  };
}

export function useOutputTokens(model: Model | undefined, { fallback = 256, fallbackMaximum = 2048, grounded = false }: {
  fallback?: number | null; fallbackMaximum?: number; grounded?: boolean;
} = {}) {
  const minimum = model?.min_output_tokens ?? 1;
  const ceiling = (grounded ? model?.max_grounded_output_tokens : undefined) ?? model?.max_output_tokens;
  const maximum = ceiling ?? Math.max(model?.default_max_tokens ?? 0, fallbackMaximum, minimum);
  return useSamplingValue(model?.name, model?.default_max_tokens ?? fallback, minimum, maximum, true);
}

export function useTemperature(model: Model | undefined, preferredDefault?: number) {
  return useSamplingValue(model?.name, preferredDefault ?? model?.default_temperature ?? 0.3,
    model?.min_temperature ?? 0, model?.max_temperature ?? 2);
}