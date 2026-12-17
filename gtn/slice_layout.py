"""Circular data layer and concentric label tracks in physical PDF points."""
import numpy as np
import plot_style as st

def layout(count,half,tracks):
    # A stadium follows the circle and extends only vertically. Calculate
    # positions by perimeter distance so slots never bunch up at the poles.
    slots=max(tracks,count+(-count)%tracks)
    pitch=15.
    base=half-2.8-tracks*pitch
    extra=max(0.,((9.4 if tracks==3 else 7.9)*slots/tracks-2*np.pi*base)/4)
    h=half+extra
    t=np.arange(count)*((2*np.pi*base+4*extra)/slots)
    a=extra
    b=a+np.pi*base
    c=b+2*extra
    d=c+np.pi*base
    phi=np.interp(t,[0,a,b,c,d,d+extra],[0,0,np.pi,np.pi,2*np.pi,2*np.pi])
    y=np.interp(t,[0,a,b,c,d,d+extra],[0,extra,extra,-extra,-extra,0])
    normals=np.c_[np.cos(phi),np.sin(phi)]
    start=normals*base+np.c_[np.zeros(count),y]
    theta=np.arange(count)*2*np.pi/slots
    pos=(base-4)*np.c_[np.cos(theta),np.sin(theta)]
    text=start+normals*(pitch*(.5+np.arange(count)%tracks))[:,None]
    angles=(np.degrees(phi)+90)%180-90
    check_clearance(pos, start, normals, text, half, h)
    return h,pos,start,normals,text,angles


def check_clearance(pos, start, u, text, half, height):
    """Reject collisions before saving. All dimensions are PDF points."""
    v = np.column_stack((-u[:, 1], u[:, 0]))
    # Padded half extents for three DejaVu Sans Mono capitals or digits.
    w, h = .93 * st.FONT, .41 * st.FONT
    if np.any(abs(text) + w * abs(u) + h * abs(v) >= [half, height]):
        raise ValueError("Network label outside panel")

    def dot(a, b):
        return (a * b).sum(axis=-1)

    def radius(k, axis):
        return w * abs(dot(u[k], axis)) + h * abs(dot(v[k], axis))

    i, j = np.triu_indices(len(text), 1)
    def separated(axis):
        return abs(dot(text[i] - text[j], axis)) > radius(i, axis) + radius(j, axis)

    if not np.all(separated(u[i]) | separated(v[i]) | separated(u[j]) | separated(v[j])):
        raise ValueError("Network labels overlap")

    # Test both segments against all oriented labels, including hidden slots.
    k = np.arange(len(text))
    for a, b in ((pos, start), (start, text - 7 * u)):
        mid = (a + b)[:, None] / 2
        vec = (b - a)[:, None] / 2
        perp = np.stack((-vec[..., 1], vec[..., 0]), axis=-1)
        perp /= np.linalg.norm(perp, axis=-1, keepdims=True)

        def clear(axis):
            return abs(dot(mid - text, axis)) > radius(k, axis) + abs(dot(vec, axis)) + .16

        if not np.all(clear(u) | clear(v) | clear(perp)):
            raise ValueError("Network leader intersects a label")
