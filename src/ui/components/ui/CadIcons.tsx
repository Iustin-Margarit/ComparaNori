import React from 'react';

export interface IconProps extends React.SVGProps<SVGSVGElement> {
  size?: number;
}

const baseProps = (size: number): React.SVGProps<SVGSVGElement> => ({
  width: size,
  height: size,
  viewBox: '0 0 16 16',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.5,
  strokeLinecap: 'round',
  strokeLinejoin: 'round',
  'aria-hidden': true,
});

/** Scattered 3D point cloud cluster glyph */
export const PointCloudIcon: React.FC<IconProps> = ({ size = 15, ...rest }) => (
  <svg {...baseProps(size)} {...rest}>
    <circle cx="4" cy="10.5" r="1.15" fill="currentColor" stroke="none" />
    <circle cx="8" cy="12" r="1.15" fill="currentColor" stroke="none" />
    <circle cx="12" cy="10" r="1.15" fill="currentColor" stroke="none" />
    <circle cx="5.5" cy="6.5" r="1.25" fill="currentColor" stroke="none" />
    <circle cx="9.8" cy="7.2" r="1.25" fill="currentColor" stroke="none" />
    <circle cx="7.8" cy="3.6" r="1.25" fill="currentColor" stroke="none" />
    <circle cx="12.6" cy="5.5" r="1" fill="currentColor" stroke="none" />
    <circle cx="3" cy="5.8" r="0.95" fill="currentColor" stroke="none" />
  </svg>
);

/** Triangulated 3D surface mesh glyph */
export const MeshTriangleIcon: React.FC<IconProps> = ({ size = 15, ...rest }) => (
  <svg {...baseProps(size)} {...rest}>
    <path d="M8 2.2L2.4 12.6h11.2L8 2.2z" />
    <path d="M8 2.2v6.6" />
    <path d="M2.4 12.6L8 8.8l5.6 3.8" />
  </svg>
);

/** Vector contours / 3D polyline glyph */
export const PolylineIcon: React.FC<IconProps> = ({ size = 15, ...rest }) => (
  <svg {...baseProps(size)} {...rest}>
    <path d="M2.2 11.8L5.5 6.4l4 3.4 4.3-6" />
    <circle cx="2.2" cy="11.8" r="1.2" fill="currentColor" stroke="none" />
    <circle cx="5.5" cy="6.4" r="1.2" fill="currentColor" stroke="none" />
    <circle cx="9.5" cy="9.8" r="1.2" fill="currentColor" stroke="none" />
    <circle cx="13.8" cy="3.8" r="1.2" fill="currentColor" stroke="none" />
  </svg>
);

/** 3D oriented clipping box glyph */
export const ClipBoxIcon: React.FC<IconProps> = ({ size = 15, ...rest }) => (
  <svg {...baseProps(size)} {...rest}>
    <path d="M8 1.9L13.4 5v6L8 14.1 2.6 11V5L8 1.9z" />
    <path d="M2.6 5L8 8.1 13.4 5" />
    <path d="M8 8.1v6" />
    <path d="M1.4 8h2.2M12.4 8h2.2" strokeDasharray="1.5 1.5" />
  </svg>
);

/** Polygon / lasso segmentation scissors glyph */
export const ScissorsLassoIcon: React.FC<IconProps> = ({ size = 15, ...rest }) => (
  <svg {...baseProps(size)} {...rest}>
    <path d="M3.2 4.5L9.5 2.4l4.1 4.2-2.2 5.4-6.4.8-1.8-4.5" strokeDasharray="2.2 1.6" />
    <circle cx="3.2" cy="4.5" r="1.3" />
    <circle cx="9.5" cy="2.4" r="1.1" fill="currentColor" stroke="none" />
    <circle cx="13.6" cy="6.6" r="1.1" fill="currentColor" stroke="none" />
    <circle cx="11.4" cy="12" r="1.1" fill="currentColor" stroke="none" />
  </svg>
);

/** 3D RGB-style XYZ transform gizmo glyph */
export const TransformGizmoIcon: React.FC<IconProps> = ({ size = 15, ...rest }) => (
  <svg {...baseProps(size)} {...rest}>
    <path d="M8 8.5V2.2" />
    <path d="M6.2 4L8 2.2 9.8 4" />
    <path d="M8 8.5l5.2 3" />
    <path d="M11.6 12.4l1.8-.8-.5-2" />
    <path d="M8 8.5l-5.2 3" />
    <path d="M4.4 12.4l-1.8-.8.5-2" />
    <circle cx="8" cy="8.5" r="1.3" fill="currentColor" stroke="none" />
  </svg>
);

export type ViewFace = 'iso' | 'top' | 'front' | 'right' | 'left' | 'back';

/** The face each standard view looks at, on an isometric cube; left and back are the far faces. */
const VIEW_FACES: Record<ViewFace, string | null> = {
  iso: null,
  top: 'M8 1.9L13.4 5 8 8 2.6 5z',
  front: 'M2.6 5L8 8v6.1L2.6 11z',
  right: 'M13.4 5L8 8v6.1l5.4-3.1z',
  left: 'M2.6 5L8 1.9V8l-5.4 3z',
  back: 'M13.4 5L8 1.9V8l5.4 3z',
};

/** Standard-view cube with the viewed face filled */
export const ViewFaceIcon: React.FC<IconProps & { face: ViewFace }> = ({ size = 15, face, ...rest }) => {
  const far = face === 'left' || face === 'back';
  return (
    <svg {...baseProps(size)} strokeWidth={1.2} {...rest}>
      {VIEW_FACES[face] && <path d={VIEW_FACES[face]!} fill="currentColor" fillOpacity={0.55} stroke="none" />}
      <path d="M8 1.9L13.4 5v6L8 14.1 2.6 11V5L8 1.9z" />
      <path d={far ? 'M8 1.9V8M2.6 11L8 8l5.4 3' : 'M2.6 5L8 8l5.4-3M8 8v6.1'} />
    </svg>
  );
};

/** ComparaNori geometric emblem */
export const ComparaNoriMark: React.FC<IconProps> = ({ size = 18, ...rest }) => (
  <svg
    width={size}
    height={size}
    viewBox="0 0 20 20"
    fill="none"
    aria-hidden="true"
    {...rest}
  >
    <rect
      x="1.5"
      y="1.5"
      width="17"
      height="17"
      rx="4.5"
      fill="var(--accent-soft)"
      stroke="var(--accent)"
      strokeWidth="1.35"
    />
    <path
      d="M10 4.6L14.8 7.4V12.6L10 15.4L5.2 12.6V7.4L10 4.6Z"
      stroke="var(--accent)"
      strokeWidth="1.35"
      strokeLinejoin="round"
    />
    <circle cx="10" cy="10" r="1.6" fill="var(--accent)" />
    <circle cx="10" cy="4.8" r="1.1" fill="var(--ok)" />
    <circle cx="14.6" cy="12.5" r="1.1" fill="var(--accent)" />
    <circle cx="5.4" cy="12.5" r="1.1" fill="var(--accent)" />
  </svg>
);
