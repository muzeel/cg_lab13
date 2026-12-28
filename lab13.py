import glfw
import OpenGL.GL as gl
import numpy as np
import math
import os

# ============================================================
#  ГЕНЕРАЦИЯ И ЗАГРУЗКА МОДЕЛИ (OBJ)
# ============================================================

def generate_torus_obj(path, R=1.0, r=0.35, seg=32, sides=16):
    """Генерирует тор (бублик - 'планета с кольцом') в формате OBJ.
    Записывает вершины (v), текстурные координаты (vt), нормали (vn) и треугольники (f)."""
    vertices, texcoords, normals = [], [], []
    for i in range(seg + 1):
        u = i / seg * 2.0 * math.pi
        for j in range(sides + 1):
            v = j / sides * 2.0 * math.pi
            cx = R + r * math.cos(v)
            x = cx * math.cos(u)
            y = r * math.sin(v)
            z = cx * math.sin(u)
            nx = math.cos(v) * math.cos(u)
            ny = math.sin(v)
            nz = math.cos(v) * math.sin(u)
            vertices.append((x, y, z))
            texcoords.append((i / seg, j / sides))
            normals.append((nx, ny, nz))

    with open(path, "w") as f:
        f.write("# Torus (planet with ring)\n")
        for v in vertices:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for t in texcoords:
            f.write(f"vt {t[0]:.6f} {t[1]:.6f}\n")
        for n in normals:
            f.write(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")
        for i in range(seg):
            for j in range(sides):
                a = i * (sides + 1) + j + 1          # 1-based
                b = a + 1
                c = a + (sides + 1)
                d = c + 1
                f.write(f"f {a}/{a}/{a} {b}/{b}/{b} {d}/{d}/{d}\n")
                f.write(f"f {a}/{a}/{a} {d}/{d}/{d} {c}/{c}/{c}\n")


def _triangulate(face):
    """Веерная триангуляция n-угольной грани."""
    out = []
    for i in range(1, len(face) - 1):
        out.append((face[0], face[i], face[i + 1]))
    return out


def load_obj(path):
    """Ручной парсер OBJ. Возвращает три numpy-массива: вершины, UV, нормали —
    в порядке, готовом к glDrawArrays."""
    v_raw, vt_raw, vn_raw, faces = [], [], [], []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if p[0] == "v":
                v_raw.append((float(p[1]), float(p[2]), float(p[3])))
            elif p[0] == "vt":
                vt_raw.append((float(p[1]), float(p[2])))
            elif p[0] == "vn":
                vn_raw.append((float(p[1]), float(p[2]), float(p[3])))
            elif p[0] == "f":
                face = []
                for tok in p[1:]:
                    c = tok.split("/")
                    vi = int(c[0]) - 1
                    ti = int(c[1]) - 1 if len(c) > 1 and c[1] else 0
                    ni = int(c[2]) - 1 if len(c) > 2 and c[2] else 0
                    face.append((vi, ti, ni))
                faces.append(face)

    out_v, out_t, out_n = [], [], []
    for face in faces:
        for tri in _triangulate(face):
            for vi, ti, ni in tri:
                out_v.append(v_raw[vi])
                out_t.append(vt_raw[ti] if ti < len(vt_raw) else (0.0, 0.0))
                out_n.append(vn_raw[ni] if ni < len(vn_raw) else (0.0, 1.0, 0.0))
    return (np.ascontiguousarray(out_v, dtype=np.float32),
            np.ascontiguousarray(out_t, dtype=np.float32),
            np.ascontiguousarray(out_n, dtype=np.float32))


# ============================================================
#  ШЕЙДЕРЫ  (работаем с каждым пикселем во фрагментном шейдере)
# ============================================================

VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aTex;
layout(location = 2) in vec3 aNormal;

uniform mat4 uModel;
uniform mat4 uView;
uniform mat4 uProj;
uniform mat3 uNormalMatrix;

out vec3 vFragPos;
out vec3 vNormal;
out vec2 vTex;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    vFragPos = worldPos.xyz;
    vNormal  = normalize(uNormalMatrix * aNormal);
    vTex     = aTex;
    gl_Position = uProj * uView * worldPos;
}
"""

FRAGMENT_SHADER = """
#version 330 core
in vec3 vFragPos;
in vec3 vNormal;
in vec2 vTex;

uniform sampler2D uTexture;
uniform vec3 uLightPos;
uniform vec3 uViewPos;
uniform vec3 uTint;
uniform float uEmissive;

out vec4 FragColor;

void main() {
    // === ПОПИКСЕЛЬНАЯ РАБОТА ===
    vec4 texColor  = texture(uTexture, vTex);
    vec3 baseColor = texColor.rgb * uTint;

    // Модель Ламберта
    vec3  N     = normalize(vNormal);
    vec3  L     = normalize(uLightPos - vFragPos);
    float diff  = max(dot(N, L), 0.0);

    // Блинн-Фонг
    vec3  V     = normalize(uViewPos - vFragPos);
    vec3  H     = normalize(L + V);
    float spec  = pow(max(dot(N, H), 0.0), 32.0);

    // Амбиент + diffuse + specular
    vec3 lit = baseColor * (0.25 + 0.75 * diff) + vec3(0.35) * spec;

    // Эмиссия (солнце светится само, без освещения)
    vec3 emis = baseColor * 1.35;
    vec3 finalColor = mix(lit, emis, uEmissive);

    FragColor = vec4(finalColor, 1.0);
}
"""


def _compile_shader(src, kind):
    sh = gl.glCreateShader(kind)
    gl.glShaderSource(sh, src)
    gl.glCompileShader(sh)
    if not gl.glGetShaderiv(sh, gl.GL_COMPILE_STATUS):
        raise RuntimeError(gl.glGetShaderInfoLog(sh))
    return sh


def create_program(vs_src, fs_src):
    vs = _compile_shader(vs_src, gl.GL_VERTEX_SHADER)
    fs = _compile_shader(fs_src, gl.GL_FRAGMENT_SHADER)
    prog = gl.glCreateProgram()
    gl.glAttachShader(prog, vs)
    gl.glAttachShader(prog, fs)
    gl.glLinkProgram(prog)
    if not gl.glGetProgramiv(prog, gl.GL_LINK_STATUS):
        raise RuntimeError(gl.glGetProgramInfoLog(prog))
    gl.glDeleteShader(vs)
    gl.glDeleteShader(fs)
    return prog


# ============================================================
#  ТЕКСТУРЫ  (генерируются попиксельно, затем идут на GPU)
# ============================================================

def create_texture(data):
    """data: (H,W,3) float32 [0..1]. Загружаем в OpenGL."""
    h, w, _ = data.shape
    data = np.flipud(data)                  # OpenGL: t=0 — низ
    img = np.ascontiguousarray((np.clip(data, 0, 1) * 255).astype(np.uint8))
    tex = gl.glGenTextures(1)
    gl.glBindTexture(gl.GL_TEXTURE_2D, tex)
    gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_RGB, w, h, 0,
                    gl.GL_RGB, gl.GL_UNSIGNED_BYTE, img)
    gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_REPEAT)
    gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_REPEAT)
    return tex


def make_stripes_texture(size, c1, c2, w=10):
    """Вертикальные полосы — при вращении вокруг оси Y хорошо видно движение."""
    tex = np.zeros((size, size, 3), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            tex[y, x] = c1 if (x // w) % 2 == 0 else c2
    return tex


def make_checker_texture(size, c1, c2, block=16):
    tex = np.zeros((size, size, 3), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            tex[y, x] = c1 if ((x // block) + (y // block)) % 2 == 0 else c2
    return tex


# ============================================================
#  КАМЕРА  (перспектива, свои матрицы)
# ============================================================

class Camera:
    def __init__(self):
        self.pos   = np.array([0.0, 8.0, 20.0], dtype=np.float32)
        self.yaw   = -90.0
        self.pitch = -20.0
        self.sensitivity = 0.1

    def forward(self):
        y = math.radians(self.yaw)
        p = math.radians(self.pitch)
        return np.array([
            math.cos(y) * math.cos(p),
            math.sin(p),
            math.sin(y) * math.cos(p),
        ], dtype=np.float32)

    def view_matrix(self):
        f = self.forward()
        f /= np.linalg.norm(f)
        right = np.cross(f, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, f)

        # lookAt (world -> camera)
        V = np.identity(4, dtype=np.float32)
        V[0, 0], V[0, 1], V[0, 2] = right
        V[1, 0], V[1, 1], V[1, 2] = up
        V[2, 0], V[2, 1], V[2, 2] = -f
        V[0, 3] = -np.dot(right, self.pos)
        V[1, 3] = -np.dot(up,    self.pos)
        V[2, 3] =  np.dot(f,     self.pos)
        return V

    def proj_matrix(self, aspect):
        fov = math.radians(60.0)
        near, far = 0.1, 500.0
        f = 1.0 / math.tan(fov / 2.0)
        P = np.zeros((4, 4), dtype=np.float32)
        P[0, 0] = f / aspect
        P[1, 1] = f
        P[2, 2] = (far + near) / (near - far)
        P[2, 3] = (2.0 * far * near) / (near - far)
        P[3, 2] = -1.0
        return P


# ============================================================
#  МАТРИЧНЫЕ ПРИМИТИВЫ (свои, numpy используется только как калькулятор)
# ============================================================

def mat_translate(x, y, z):
    m = np.identity(4, dtype=np.float32)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


def mat_scale(s):
    m = np.identity(4, dtype=np.float32)
    m[0, 0] = m[1, 1] = m[2, 2] = s
    return m


def mat_rotate_y(a):
    c, s = math.cos(a), math.sin(a)
    m = np.identity(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def mat_rotate_x(a):
    c, s = math.cos(a), math.sin(a)
    m = np.identity(4, dtype=np.float32)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def mat_normal(model):
    """Нормальная матрица = transpose(inverse(model[:3,:3]))."""
    m3 = model[:3, :3]
    inv = np.linalg.inv(m3)
    return np.ascontiguousarray(inv.T.astype(np.float32))


# ============================================================
#  MAIN
# ============================================================

def main():
    if not glfw.init():
        return

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    title = ("Lab 13: Solar System | WASD - move, Mouse/Arrows - look, "
             "Space/Shift - up/down, ESC - quit")
    win = glfw.create_window(1280, 720, title, None, None)
    if not win:
        glfw.terminate()
        return

    glfw.make_context_current(win)
    glfw.set_input_mode(win, glfw.CURSOR, glfw.CURSOR_DISABLED)

    # --- Модель (один раз в память GPU) ---
    obj_path = "torus.obj"
    if not os.path.exists(obj_path):
        generate_torus_obj(obj_path)
    vertices, texcoords, normals = load_obj(obj_path)
    n_vertices = len(vertices)

    vao = gl.glGenVertexArrays(1)
    gl.glBindVertexArray(vao)

    for loc, arr, comps in ((0, vertices, 3), (1, texcoords, 2), (2, normals, 3)):
        vbo = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_STATIC_DRAW)
        gl.glVertexAttribPointer(loc, comps, gl.GL_FLOAT, False, 0, None)
        gl.glEnableVertexAttribArray(loc)

    gl.glBindVertexArray(0)

    # --- Шейдеры ---
    prog = create_program(VERTEX_SHADER, FRAGMENT_SHADER)
    U = lambda name: gl.glGetUniformLocation(prog, name)
    uModel, uView, uProj, uNormMat = U("uModel"), U("uView"), U("uProj"), U("uNormalMatrix")
    uTexture, uLightPos, uViewPos  = U("uTexture"), U("uLightPos"), U("uViewPos")
    uTint, uEmissive = U("uTint"), U("uEmissive")

    # --- Текстуры ---
    tex_sun = create_texture(make_checker_texture(128, (1.0, 1.0, 0.3), (1.0, 0.6, 0.0)))
    tex_p1  = create_texture(make_stripes_texture(128, (0.25, 0.55, 1.0), (0.10, 0.30, 0.75)))
    tex_p2  = create_texture(make_stripes_texture(128, (1.0, 0.35, 0.30), (0.70, 0.10, 0.15)))
    tex_p3  = create_texture(make_stripes_texture(128, (0.35, 1.0, 0.40), (0.10, 0.55, 0.15)))
    tex_p4  = create_texture(make_stripes_texture(128, (1.0, 0.65, 0.90), (0.70, 0.30, 0.55)))
    tex_p5  = create_texture(make_stripes_texture(128, (0.95, 0.95, 1.0), (0.55, 0.55, 0.80)))

    # (радиус_орбиты, размер, скорость_орбиты, скорость_вращения, текстура, тон, эмиссия)
    planets = [
        ( 0.0, 2.0, 0.00, 0.30, tex_sun, (1.5, 1.2, 0.5), 1.0),  # Солнце
        ( 5.0, 0.8, 0.80, 1.50, tex_p1,  (1.0, 1.0, 1.0), 0.0),
        ( 7.0, 1.0, 0.55, 1.20, tex_p2,  (1.0, 1.0, 1.0), 0.0),
        ( 9.0, 0.7, 0.40, 2.00, tex_p3,  (1.0, 1.0, 1.0), 0.0),
        (11.0, 1.2, 0.30, 0.80, tex_p4,  (1.0, 1.0, 1.0), 0.0),
        (13.0, 0.6, 0.20, 2.50, tex_p5,  (1.0, 1.0, 1.0), 0.0),
    ]

    camera = Camera()

    # --- Мышь ---
    state = {"first": True, "lx": 640.0, "ly": 360.0}
    def mouse_cb(_win, xpos, ypos):
        if state["first"]:
            state["lx"], state["ly"] = xpos, ypos
            state["first"] = False
        dx = xpos - state["lx"]
        dy = state["ly"] - ypos
        state["lx"], state["ly"] = xpos, ypos
        camera.yaw   += dx * camera.sensitivity
        camera.pitch += dy * camera.sensitivity
        camera.pitch = max(-89.0, min(89.0, camera.pitch))
    glfw.set_cursor_pos_callback(win, mouse_cb)

    gl.glEnable(gl.GL_DEPTH_TEST)
    gl.glClearColor(0.02, 0.02, 0.05, 1.0)

    prev_t = glfw.get_time()
    t = 0.0

    while not glfw.window_should_close(win):
        now = glfw.get_time()
        dt  = now - prev_t
        prev_t = now
        t += dt

        # --- Управление ---
        fwd = camera.forward(); fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        speed = 8.0 * dt

        if glfw.get_key(win, glfw.KEY_W)     == glfw.PRESS: camera.pos += fwd * speed
        if glfw.get_key(win, glfw.KEY_S)     == glfw.PRESS: camera.pos -= fwd * speed
        if glfw.get_key(win, glfw.KEY_A)     == glfw.PRESS: camera.pos -= right * speed
        if glfw.get_key(win, glfw.KEY_D)     == glfw.PRESS: camera.pos += right * speed
        if glfw.get_key(win, glfw.KEY_SPACE) == glfw.PRESS: camera.pos[1] += speed
        if glfw.get_key(win, glfw.KEY_LEFT_SHIFT) == glfw.PRESS: camera.pos[1] -= speed
        if glfw.get_key(win, glfw.KEY_ESCAPE) == glfw.PRESS:
            glfw.set_window_should_close(win, True)

        # Поворот стрелками (альтернатива мыши)
        if glfw.get_key(win, glfw.KEY_LEFT)  == glfw.PRESS: camera.yaw   -= 90 * dt
        if glfw.get_key(win, glfw.KEY_RIGHT) == glfw.PRESS: camera.yaw   += 90 * dt
        if glfw.get_key(win, glfw.KEY_UP)    == glfw.PRESS: camera.pitch += 90 * dt
        if glfw.get_key(win, glfw.KEY_DOWN)  == glfw.PRESS: camera.pitch -= 90 * dt
        camera.pitch = max(-89.0, min(89.0, camera.pitch))

        # --- Рисование ---
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        w, h = glfw.get_framebuffer_size(win)
        gl.glViewport(0, 0, w, h)
        aspect = w / h if h > 0 else 1.0

        gl.glUseProgram(prog)
        # transpose=True: numpy-матрицы в row-major -> OpenGL воспринимает корректно
        gl.glUniformMatrix4fv(uView, 1, True, camera.view_matrix())
        gl.glUniformMatrix4fv(uProj, 1, True, camera.proj_matrix(aspect))
        gl.glUniform3f(uLightPos, 0.0, 0.0, 0.0)     # свет в центре (солнце)
        gl.glUniform3f(uViewPos, *camera.pos)
        gl.glUniform1i(uTexture, 0)

        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindVertexArray(vao)

        for (orbit_r, size, orbit_s, spin_s, tex, tint, emissive) in planets:
            ang = t * orbit_s
            ox, oz = math.cos(ang) * orbit_r, math.sin(ang) * orbit_r
            spin = t * spin_s

            # model = T(орбита) * R_y(собственное вращение) * R_x(наклон) * S(размер)
            model = (mat_translate(ox, 0.0, oz)
                     @ mat_rotate_y(spin)
                     @ mat_rotate_x(0.35)      # небольшой наклон
                     @ mat_scale(size))
            nrm = mat_normal(model)

            gl.glUniformMatrix4fv(uModel, 1, True, model)
            gl.glUniformMatrix3fv(uNormMat, 1, True, nrm)
            gl.glUniform3f(uTint, *tint)
            gl.glUniform1f(uEmissive, emissive)
            gl.glBindTexture(gl.GL_TEXTURE_2D, tex)

            gl.glDrawArrays(gl.GL_TRIANGLES, 0, n_vertices)

        gl.glBindVertexArray(0)
        glfw.swap_buffers(win)
        glfw.poll_events()

    glfw.terminate()


if __name__ == "__main__":
    main()