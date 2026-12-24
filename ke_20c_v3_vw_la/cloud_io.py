# SPDX-License-Identifier: Apache-2.0
"""Pure NumPy VTP/NPZ writer. No environment or device side effects."""
import numpy as np
import xml.etree.ElementTree as ET


def vtk_array(parent, name, a, dtype='Float64', components=1):
    attrs = {'type':dtype,'format':'ascii','NumberOfComponents':str(components)}
    if name is not None: attrs['Name']=name
    node = ET.SubElement(parent,'DataArray',attrs)
    arr = np.asarray(a).ravel()
    node.text = ' '.join(map(str,arr.tolist())) if dtype.startswith('Int') else ' '.join(format(float(v),'.17g') for v in arr)


def write_cloud(base, data):
    n = len(data['x'])
    root = ET.Element('VTKFile',type='PolyData',version='0.1',byte_order='LittleEndian')
    piece = ET.SubElement(ET.SubElement(root,'PolyData'),'Piece',NumberOfPoints=str(n),NumberOfVerts=str(n),NumberOfLines='0',NumberOfStrips='0',NumberOfPolys='0')
    pd = ET.SubElement(piece,'PointData')
    for key,value in data.items():
        a = np.asarray(value).reshape(n,-1)
        if not np.isfinite(a).all(): raise ValueError(f'Nonfinite {base}: {key}')
        vtk_array(pd,key,a,components=a.shape[1])
    xyz = np.column_stack([data['x'],data['y'],np.zeros(n)])
    vtk_array(ET.SubElement(piece,'Points'),None,xyz,components=3)
    verts=ET.SubElement(piece,'Verts')
    vtk_array(verts,'connectivity',np.arange(n),'Int64')
    vtk_array(verts,'offsets',np.arange(1,n+1),'Int64')
    ET.ElementTree(root).write(base.with_suffix('.vtp'),encoding='utf-8',xml_declaration=True)
    np.savez_compressed(base.with_suffix('.npz'),**data)


