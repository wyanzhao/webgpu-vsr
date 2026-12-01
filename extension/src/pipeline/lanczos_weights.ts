function sinc(x: number): number {
  return x === 0 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
}

export function lanczos3Taps(center: number): { first: number; weights: number[] } {
  const first = Math.floor(center) - 2;
  const weights = Array.from({ length: 6 }, (_, i) => {
    const distance = center - first - i;
    return Math.abs(distance) < 3 ? sinc(distance) * sinc(distance / 3) : 0;
  });
  const sum = weights.reduce((a, b) => a + b);
  return { first, weights: weights.map((weight) => weight / sum) };
}
