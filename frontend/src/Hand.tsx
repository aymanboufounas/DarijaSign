const outline =
  "M136 286 C131 258 124 244 106 224 L53 162 C39 142 57 129 74 141 L114 175 Q121 181 118 164 L94 66 C90 46 114 42 120 60 L146 142 L142 34 C142 13 168 13 170 34 L178 139 L195 48 C199 28 224 33 222 53 L211 149 L235 87 C243 69 265 80 259 99 L236 184 Q229 228 204 255 L203 286";
const points = [
  [162, 260],
  [119, 209],
  [98, 182],
  [73, 158],
  [54, 148],
  [132, 156],
  [120, 116],
  [111, 84],
  [106, 57],
  [165, 147],
  [161, 101],
  [158, 64],
  [156, 31],
  [195, 151],
  [202, 111],
  [205, 78],
  [209, 45],
  [219, 163],
  [232, 129],
  [241, 106],
  [249, 86],
];
export default function Hand() {
  return (
    <svg className="hand" viewBox="0 0 320 320" aria-hidden="true">
      <defs>
        <linearGradient id="edge" x2="0" y2="1">
          <stop stopColor="#95fff1" />
          <stop offset=".72" stopColor="#20daca" />
          <stop offset="1" stopColor="#20daca" stopOpacity="0" />
        </linearGradient>
        <linearGradient id="skin" x2="0" y2="1">
          <stop stopColor="#37e0cf" stopOpacity=".28" />
          <stop offset="1" stopColor="#2cfbce" stopOpacity="0" />
        </linearGradient>
        <clipPath id="shape">
          <path d={outline} />
        </clipPath>
      </defs>
      <g stroke="#45c9bf" fill="none" opacity=".19">
        {[111, 133, 151].map((r, i) => (
          <circle
            key={r}
            cx="160"
            cy="158"
            r={r}
            strokeDasharray={i === 2 ? "1 6" : "none"}
          />
        ))}
      </g>
      <path
        d={outline}
        stroke="url(#edge)"
        fill="url(#skin)"
        strokeWidth="1.4"
      />
      <g
        clipPath="url(#shape)"
        stroke="#6bfff0"
        fill="none"
        opacity=".23"
        strokeWidth=".7"
      >
        {Array.from({ length: 34 }, (_, i) => (
          <path
            key={i}
            d={`M28 ${i * 9} q120 -36 238 0 M${i * 8} 0 Q${i * 7 + 38} 230 ${i * 4 + 96} 289`}
          />
        ))}
      </g>
      <g stroke="#70fcea" strokeWidth="1.4" fill="none">
        {[1, 5, 9, 13, 17].map((i) => (
          <polyline
            key={i}
            points={[points[0], ...points.slice(i, i + 4)]
              .map((a) => a.join(","))
              .join(" ")}
          />
        ))}
        <polyline points="119,209 132,156 165,147 195,151 219,163" />
      </g>
      {points.map(([x, y], i) => (
        <g key={x} transform={`translate(${x} ${y})`}>
          <circle r={i % 4 === 0 ? 10 : 7} fill="#37ffe3" opacity=".19" />
          <circle r={i % 4 === 0 ? 4.5 : 3} fill="#cafff8" stroke="#15f4d0" />
        </g>
      ))}
    </svg>
  );
}
