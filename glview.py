"""Offscreen OpenGL renderer for the viewport: skinned meshes, floor grid, lines.

It draws into a framebuffer of a hidden GLFW window and hands the pixels back,
so the tkinter canvas only has to show an image. Raises on import or in
Renderer() if OpenGL is not usable; the caller then falls back to bones.
"""
import ctypes

import glfw
import numpy as np
from OpenGL import GL

MESH_VS = """
#version 330 core
layout(location = 0) in vec3 pos;
layout(location = 1) in vec3 nrm;
uniform mat4 view, proj;
out vec3 v_normal;
out vec3 v_position;
void main() {
    v_normal = nrm;
    v_position = pos;
    gl_Position = proj * view * vec4(pos, 1.0);
}
"""
# lit as in Vivo VideoMocap (vivo_mocap/gl.py), whose Y axis is this program's Z
MESH_FS = """
#version 330 core
in vec3 v_normal;
in vec3 v_position;
uniform vec3 colour;
uniform vec3 eye;
uniform float alpha;
out vec4 frag;
void main() {
    vec3 n = normalize(v_normal);
    vec3 to_eye = normalize(eye - v_position);
    if (dot(n, to_eye) < 0.0) n = -n;
    vec3 key_dir = normalize(vec3(0.4, -0.5, 0.9));
    // clamp before pow: pow of a (rounding) negative base is undefined and shows as coloured blotches
    float key = clamp(dot(n, key_dir), 0.0, 1.0);
    float fill = clamp(dot(n, to_eye), 0.0, 1.0);
    float rim = pow(clamp(1.0 - fill, 0.0, 1.0), 3.0);
    float spec = pow(clamp(dot(n, normalize(key_dir + to_eye)), 0.0, 1.0), 40.0) * 0.18;
    vec3 c = colour * (0.22 + 0.55 * key + 0.28 * fill) + vec3(spec) + rim * 0.18 * vec3(0.6, 0.8, 1.0);
    frag = vec4(c, alpha);
}
"""
LINE_VS = """
#version 330 core
layout(location = 0) in vec3 pos;
uniform mat4 view, proj;
void main() { gl_Position = proj * view * vec4(pos, 1.0); }
"""
LINE_FS = """
#version 330 core
uniform vec4 colour;
out vec4 frag;
void main() { frag = colour; }
"""


def program(vs, fs):
    def compile_(src, kind):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode(errors="replace"))
        return s
    p = GL.glCreateProgram()
    for s in (compile_(vs, GL.GL_VERTEX_SHADER), compile_(fs, GL.GL_FRAGMENT_SHADER)):
        GL.glAttachShader(p, s)
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode(errors="replace"))
    return p


class Renderer:
    def __init__(self, samples=4):
        if not glfw.init():
            raise RuntimeError("GLFW could not start")
        glfw.window_hint(glfw.VISIBLE, False)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        self.win = glfw.create_window(64, 64, "mocap-refine offscreen", None, None)
        if not self.win:
            raise RuntimeError("no OpenGL 3.3 context")
        glfw.make_context_current(self.win)
        self.samples = samples
        self.mesh_prog, self.line_prog = program(MESH_VS, MESH_FS), program(LINE_VS, LINE_FS)
        self.size = (0, 0)
        self.fbo = self.resolve = None
        self.mesh_vao = GL.glGenVertexArrays(1)
        self.mesh_vbo, self.mesh_ebo = GL.glGenBuffers(1), GL.glGenBuffers(1)
        self.line_vao, self.line_vbo = GL.glGenVertexArrays(1), GL.glGenBuffers(1)
        self.n_index = self.n_vert = 0
        GL.glBindVertexArray(self.line_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.line_vbo)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 12, ctypes.c_void_p(0))
        GL.glBindVertexArray(0)

    def set_mesh(self, tris, n_verts):
        """Triangle indices of the mesh; the vertices are sent with every draw."""
        tris = np.ascontiguousarray(tris, dtype=np.uint32)
        self.n_index, self.n_vert = tris.size, n_verts
        GL.glBindVertexArray(self.mesh_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.mesh_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, n_verts * 24, None, GL.GL_STREAM_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, False, 24, ctypes.c_void_p(12))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self.mesh_ebo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, tris.nbytes, tris, GL.GL_STATIC_DRAW)
        GL.glBindVertexArray(0)

    def resize(self, w, h):
        if (w, h) == self.size:
            return
        self.size = (w, h)
        if self.fbo is not None:
            GL.glDeleteFramebuffers(2, [self.fbo, self.resolve])
            GL.glDeleteRenderbuffers(3, self.buffers)
        colour, depth, flat = GL.glGenRenderbuffers(3)
        self.buffers = [colour, depth, flat]
        self.fbo, self.resolve = GL.glGenFramebuffers(2)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, colour)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, self.samples, GL.GL_RGB8, w, h)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, colour)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, depth)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, self.samples, GL.GL_DEPTH_COMPONENT24, w, h)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, depth)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.resolve)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, flat)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_RGB8, w, h)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, flat)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("framebuffer incomplete")

    # ---- one frame
    def begin(self, w, h, background):
        self.resize(w, h)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, w, h)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glClearColor(*background, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_MULTISAMPLE)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)

    def viewport(self, rect, view, proj):
        """Draw the following items into rect (x0, y0, x1, y1; y down from the top) with this camera."""
        x0, y0, x1, y1 = rect
        h = self.size[1]
        GL.glViewport(x0, h - y1, x1 - x0, y1 - y0)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        GL.glScissor(x0, h - y1, x1 - x0, y1 - y0)
        self.view = np.ascontiguousarray(view.T, dtype=np.float32)
        self.eye = -view[:3, :3].T @ view[:3, 3]
        self.proj = np.ascontiguousarray(proj.T, dtype=np.float32)

    def _camera(self, prog):
        GL.glUseProgram(prog)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, "view"), 1, False, self.view)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(prog, "proj"), 1, False, self.proj)

    def mesh(self, verts, normals, colour, alpha=1.0, flat=False):
        data = np.empty((self.n_vert, 6), dtype=np.float32)
        data[:, :3], data[:, 3:] = verts, normals
        self._camera(self.mesh_prog)
        GL.glUniform3f(GL.glGetUniformLocation(self.mesh_prog, "colour"), *colour)
        GL.glUniform3f(GL.glGetUniformLocation(self.mesh_prog, "eye"), *self.eye)
        GL.glUniform1f(GL.glGetUniformLocation(self.mesh_prog, "alpha"), alpha)
        GL.glBindVertexArray(self.mesh_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.mesh_vbo)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, data.nbytes, data)
        draw = lambda: GL.glDrawElements(GL.GL_TRIANGLES, self.n_index, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        if alpha < 1 and not flat:  # see-through: only its front, and only where it differs from what is there already
            GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
            GL.glPolygonOffset(1.0, 2.0)
            GL.glColorMask(False, False, False, False)
            draw()
            GL.glColorMask(True, True, True, True)
            GL.glDepthFunc(GL.GL_LEQUAL)
            draw()
            GL.glDepthFunc(GL.GL_LESS)
            GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        else:
            draw()
        GL.glBindVertexArray(0)

    def shadow(self, verts, floor):
        """The mesh pressed flat onto the floor, dark and see-through."""
        flat = np.array(verts, dtype=np.float32)
        flat[:, 2] = floor
        GL.glDepthMask(False)
        self.mesh(flat, np.array([0.0, 0.0, 1.0], dtype=np.float32), (0.0, 0.0, 0.0), 0.28, flat=True)
        GL.glDepthMask(True)

    def lines(self, points, colour, width=1.0, strip=False, depth=True):
        pts = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 3)
        if len(pts) < 2:
            return
        self._camera(self.line_prog)
        GL.glUniform4f(GL.glGetUniformLocation(self.line_prog, "colour"), *colour)
        if not depth:
            GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glBindVertexArray(self.line_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.line_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pts.nbytes, pts, GL.GL_STREAM_DRAW)
        GL.glDrawArrays(GL.GL_LINE_STRIP if strip else GL.GL_LINES, 0, len(pts))
        GL.glBindVertexArray(0)
        if not depth:
            GL.glEnable(GL.GL_DEPTH_TEST)

    def end(self):
        """Pixels of the finished frame: RGB bytes, rows bottom to top as OpenGL has them.

        They are handed over as they come. Turning the rows round here (a reversed numpy view) made
        the caller's image conversion ten times slower than letting the image library read them
        bottom-up, which is what cost most of the time per frame in a large window.
        """
        w, h = self.size
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self.fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self.resolve)
        GL.glBlitFramebuffer(0, 0, w, h, 0, 0, w, h, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.resolve)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        return GL.glReadPixels(0, 0, w, h, GL.GL_RGB, GL.GL_UNSIGNED_BYTE)
