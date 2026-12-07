import { useEffect, useState } from "react";

import { FactionEmblem } from "./DotaIcons";

interface TeamLogoImgProps {
  src: string | null | undefined;
  side: "radiant" | "dire";
  size?: number;
}

export function TeamLogoImg({ src, side, size = 16 }: TeamLogoImgProps) {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  if (!src || failed) {
    return <FactionEmblem side={side} size={size} />;
  }

  return (
    <img
      src={src}
      alt=""
      width={size}
      height={size}
      className="team-logo-img"
      style={{ width: size, height: size }}
      loading="lazy"
      decoding="async"
      aria-hidden="true"
      onError={() => setFailed(true)}
    />
  );
}
