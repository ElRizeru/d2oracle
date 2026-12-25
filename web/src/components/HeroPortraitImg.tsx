import { useState } from "react";

interface HeroPortraitImgProps {
  src: string | null | undefined;
  alt: string;
  fallbackText: string;
  width: number;
  height: number;
  decorative?: boolean;
}

export function HeroPortraitImg({
  src,
  alt,
  fallbackText,
  width,
  height,
  decorative = false,
}: HeroPortraitImgProps) {
  const [failedSrc, setFailedSrc] = useState<string | null>(null);
  const failed = Boolean(src && failedSrc === src);

  if (!src || failed) {
    return (
      <span
        className="asset-fallback"
        aria-hidden={decorative ? true : undefined}
        title={decorative ? undefined : alt}
      >
        {fallbackText}
      </span>
    );
  }

  return (
    <img
      src={src}
      alt={decorative ? "" : alt}
      width={width}
      height={height}
      loading="lazy"
      decoding="async"
      onError={() => setFailedSrc(src)}
    />
  );
}
