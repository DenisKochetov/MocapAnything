import argparse, os, sys
from pathlib import Path
import bpy

# Reuse functions from the project render script.
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'utils'))
from blender_mesh_utils import set_hdri_background, update_mesh_vertices, update_mesh_vertices_from_obj
import math
import numpy as np
from mathutils import Vector

argv = sys.argv
argv = argv[argv.index('--') + 1:] if '--' in argv else []
parser = argparse.ArgumentParser()
parser.add_argument('--jobs-file', required=True)
parser.add_argument('--scene', required=True)
parser.add_argument('--character-folder', required=True)
parser.add_argument('--hdri', default='transparent')
args = parser.parse_args(argv)

bpy.ops.wm.open_mainfile(filepath=args.scene)
render_engine = os.environ.get('BLENDER_RENDER_ENGINE', 'BLENDER_EEVEE_NEXT')
bpy.context.scene.render.engine = render_engine
bpy.context.scene.render.resolution_percentage = int(os.environ.get('BLENDER_RESOLUTION_PERCENT', '100'))
bpy.context.scene.render.use_persistent_data = True
if render_engine == 'CYCLES':
    bpy.context.scene.cycles.samples = int(os.environ.get('BLENDER_CYCLES_SAMPLES', '128'))
    bpy.context.scene.cycles.use_denoising = os.environ.get('BLENDER_DENOISE', '1') == '1'
    bpy.context.scene.cycles.device = 'GPU'
elif render_engine == 'BLENDER_EEVEE_NEXT':
    bpy.context.scene.eevee.taa_render_samples = int(os.environ.get('BLENDER_EEVEE_SAMPLES', '8'))

if args.hdri and os.path.exists(args.hdri):
    set_hdri_background(args.hdri)

# Import textured base mesh once.
base_obj_path = os.path.join(args.character_folder, 'base_mesh.obj')
bpy.ops.wm.obj_import(filepath=base_obj_path)
base_obj = [o for o in bpy.context.selected_objects if o.type == 'MESH'][0]
base_obj.rotation_euler = (math.radians(90), 0, 0)

# Match the original material cleanup. This matters more in EEVEE than Cycles:
# normal/bump links can make the textured fur render much darker.
for mat in base_obj.data.materials:
    if not mat:
        continue
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = nt.nodes
    links = nt.links

    principled = None
    for node in nodes:
        if node.type == 'BSDF_PRINCIPLED':
            principled = node
            break
    if principled is None:
        continue

    tex_node = None
    for node in nodes:
        if node.type == 'TEX_IMAGE' and node.image is not None:
            tex_node = node
            break

    if tex_node is not None and tex_node.image is not None:
        tex_name = os.path.basename(bpy.path.abspath(tex_node.image.filepath))
        tex_path = os.path.join(args.character_folder, tex_name)
        if os.path.exists(tex_path):
            tex_node.image = bpy.data.images.load(tex_path, check_existing=True)
            base_color_input = principled.inputs['Base Color']
            for link in list(base_color_input.links):
                links.remove(link)
            links.new(tex_node.outputs['Color'], base_color_input)

    principled.inputs['Roughness'].default_value = 0.7

    normal_in = principled.inputs.get('Normal')
    if normal_in is not None:
        for link in list(normal_in.links):
            links.remove(link)

    for node in list(nodes):
        if node.type in {'NORMAL_MAP', 'BUMP'}:
            for out_sock in node.outputs:
                for link in list(out_sock.links):
                    links.remove(link)
            nodes.remove(node)

with open(args.jobs_file, 'r') as f:
    jobs = [line.strip().split('\t') for line in f if line.strip()]

image_format = os.environ.get('BLENDER_IMAGE_FORMAT', 'PNG').upper()
if image_format in {'JPEG', 'JPG'}:
    bpy.context.scene.render.image_settings.file_format = 'JPEG'
    bpy.context.scene.render.image_settings.quality = int(os.environ.get('BLENDER_JPEG_QUALITY', '90'))
    ext = '.jpg'
else:
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    ext = '.png'

for mesh_folder, output_dir, camera_traj_path in jobs:
    os.makedirs(output_dir, exist_ok=True)
    mesh_files = sorted(os.listdir(mesh_folder))
    camera_traj = np.load(camera_traj_path) if camera_traj_path else None
    for frame_idx, name in enumerate(mesh_files):
        update_mesh_vertices_from_obj(base_obj, os.path.join(mesh_folder, name))
        camera = bpy.data.objects['Camera']
        if camera_traj is not None:
            camera.location = Vector(camera_traj[frame_idx])
        else:
            camera.location = Vector((0., -2.9231, 1.0))
        bpy.context.scene.camera = camera
        bpy.context.scene.render.filepath = os.path.join(output_dir, f'{frame_idx:05d}{ext}')
        bpy.ops.render.render(write_still=True)

bpy.ops.wm.quit_blender()
