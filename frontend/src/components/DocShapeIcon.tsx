import { getDocShape2D, getDocShape3D } from '../constants/shapes';

interface DocShapeIconProps {
  index: number;
  color: string;
  dimensions?: 2 | 3;
}

export function DocShapeIcon({
  index,
  color,
  dimensions = 2,
}: DocShapeIconProps) {
  const shape = dimensions === 3 ? getDocShape3D(index) : getDocShape2D(index);

  const renderGlyph = () => {
    switch (shape) {
      case 'circle':
        return <circle cx="6" cy="6" r="4.2" fill={color} />;
      case 'circle-open':
        return (
          <circle
            cx="6"
            cy="6"
            r="3.8"
            fill="none"
            stroke={color}
            strokeWidth="1.7"
          />
        );
      case 'triangle-up':
        return <polygon points="6,1.4 10.6,10 1.4,10" fill={color} />;
      case 'triangle-down':
        return <polygon points="1.4,2 10.6,2 6,10.6" fill={color} />;
      case 'triangle-left':
        return <polygon points="1.4,6 10,1.4 10,10.6" fill={color} />;
      case 'triangle-right':
        return <polygon points="10.6,6 2,1.4 2,10.6" fill={color} />;
      case 'square':
        return <rect x="2" y="2" width="8" height="8" rx="1" fill={color} />;
      case 'square-open':
        return (
          <rect
            x="2.2"
            y="2.2"
            width="7.6"
            height="7.6"
            rx="1"
            fill="none"
            stroke={color}
            strokeWidth="1.7"
          />
        );
      case 'diamond-open':
        return (
          <polygon
            points="6,1.4 10.6,6 6,10.6 1.4,6"
            fill="none"
            stroke={color}
            strokeWidth="1.6"
          />
        );
      case 'hexagon':
      case 'hexagon2':
        return (
          <polygon
            points="6,1.2 10.2,3.6 10.2,8.4 6,10.8 1.8,8.4 1.8,3.6"
            fill={color}
          />
        );
      case 'triangle-ne':
      case 'triangle-se':
      case 'triangle-sw':
      case 'triangle-nw':
        return <polygon points="2,2 10,2 10,10" fill={color} />;
      case 'pentagon':
        return (
          <polygon
            points="6,1.3 10.5,4.6 8.8,10.2 3.2,10.2 1.5,4.6"
            fill={color}
          />
        );
      case 'octagon':
        return (
          <polygon
            points="4.2,1.4 7.8,1.4 10.6,4.2 10.6,7.8 7.8,10.6 4.2,10.6 1.4,7.8 1.4,4.2"
            fill={color}
          />
        );
      case 'star':
      case 'star-square':
      case 'star-triangle-up':
      case 'star-triangle-down':
        return (
          <polygon
            points="6,1.1 7.4,4.2 10.8,4.6 8.2,7 8.9,10.4 6,8.7 3.1,10.4 3.8,7 1.2,4.6 4.6,4.2"
            fill={color}
          />
        );
      case 'hexagram':
        return (
          <polygon
            points="6,1 7.3,3.7 10.3,3.5 8.6,6 10.3,8.5 7.3,8.3 6,11 4.7,8.3 1.7,8.5 3.4,6 1.7,3.5 4.7,3.7"
            fill={color}
          />
        );
      case 'hourglass':
        return (
          <polygon points="2,1.8 10,1.8 6,6 10,10.2 2,10.2 6,6" fill={color} />
        );
      case 'bowtie':
        return (
          <polygon points="1.8,2 6,6 1.8,10 1.8,2 10.2,2 6,6 10.2,10" fill={color} />
        );
      case 'cross':
      case 'circle-cross':
      case 'square-cross':
        return (
          <path
            d="M4.8 1.5h2.4v3.3h3.3v2.4H7.2v3.3H4.8V7.2H1.5V4.8h3.3z"
            fill={color}
          />
        );
      case 'x':
      case 'circle-x':
      case 'square-x':
        return (
          <path
            d="M2.2 2.2L9.8 9.8M9.8 2.2L2.2 9.8"
            stroke={color}
            strokeWidth="2.1"
            strokeLinecap="round"
          />
        );
    }
  };

  return (
    <svg
      width="12"
      height="12"
      viewBox="0 0 12 12"
      aria-label={`Shape ${shape}`}
      className="shrink-0"
    >
      {renderGlyph()}
    </svg>
  );
}
