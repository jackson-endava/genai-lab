import { useState } from 'react';
import type { Model } from './api';

export function useOutputTokens(model: Model | undefined, fallback: number | null = 256, fallbackMaximum = 2048) {
  const name = model?.name;
  const [edit, setEdit] = useState<{ name: string | undefined; value: string }>();
  const manual = edit?.name === name ? edit?.value : undefined;
  const automatic = model?.default_max_tokens ?? fallback;
  const maximum = model?.max_output_tokens ?? Math.max(model?.default_max_tokens ?? 0, fallbackMaximum);
  const override = manual ? Number(manual) : undefined;
  return {
    value: manual ?? automatic ?? '',
    placeholder: automatic?.toString() ?? 'Auto',
    maximum,
    override,
    valid: override === undefined || (Number.isInteger(override) && override >= 1 && override <= maximum),
    setValue: (value: string) => setEdit({ name, value }),
  };
}