/** bacterial_leaf_blight → Bacterial leaf blight */
export function formatClassName(name: string): string {
  return name
    .split("_")
    .map((part, i) =>
      i === 0 ? part.charAt(0).toUpperCase() + part.slice(1) : part,
    )
    .join(" ");
}

export function formatPercent(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}
