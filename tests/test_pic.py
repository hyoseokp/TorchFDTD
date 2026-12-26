"""Guided modes and port S-parameters of a Project, and the MCP tools that expose them."""
import numpy as np
import pytest

from torchfdtd import Material, Project, Region, Structure, device_s_parameters, waveguide_modes
from torchfdtd import mcp_server as tools

FACES = {f'z_{side}': dict(kind='periodic') for side in ('min', 'max')}
WINDOW = (2., .5)
PORTS = [dict(name='o1', center_um=(-.62, 0, 0), orientation=180), dict(name='o2', center_um=(.62, 0, 0), orientation=0)]


def slab_guide(**region):
    """A 0.65 um guide, its edges off the grid lines, uniform in z, on a coarse mesh that a CPU solves in seconds."""
    return Project(region=Region(**{**dict(dimension='3d', size=(3.6, 3., .5), mesh=.1, pml_cells=5, steps=10, backend='cpu',
                                           boundaries=FACES, material_sampling='yee'), **region}),
                   materials=[Material(name='core', index=2), Material(name='gold', model='drude')],
                   structures=[Structure(id='guide', material='core', size=(9, .65, 1))])


def test_waveguide_modes_report_index_and_polarization():
    out = waveguide_modes(slab_guide(), wavelength_um=1.55, num_modes=2)
    assert out['shape'] == [30, 5] and out['mesh_um'] == [.1, .1]
    first, second = out['modes']
    assert 2 > first['neff'] > second['neff'] and first['guided']
    for mode in out['modes']:
        assert sum(mode['electric_fraction'].values()) == pytest.approx(1)
        assert max(mode['electric_fraction'].values()) > .99
    fine = waveguide_modes(slab_guide(), mesh_um=.05)
    assert fine['shape'] == [60, 10]
    # The project's own transverse steps are used, not its nominal mesh.
    steps = waveguide_modes(slab_guide(mesh_steps=(.1, .05, .05)))
    assert steps['mesh_um'] == [.05, .05] and steps['modes'] == fine['modes']
    with pytest.raises(ValueError, match='pass mesh_um'):
        waveguide_modes(slab_guide(mesh_type='graded'))


def test_straight_guide_transmits_with_the_phase_of_its_mode():
    seen = []
    project = slab_guide()
    out = device_s_parameters(project, PORTS, wavelengths_um=(1.5, 1.55), aperture_um=WINDOW, on_progress=seen.append)
    assert out.channels == (('o1', 0), ('o2', 0)) and out.s.shape == (2, 2, 2) and out.device == 'cpu'
    assert [p.center_um[0] for p in out.ports] == pytest.approx([-.6, .6]) and [p.direction for p in out.ports] == [1, -1]
    np.testing.assert_allclose(abs(out.s[:, 1, 0])**2, 1, atol=2e-3)
    assert abs(out.s[:, 0, 0]).max() < 1e-2 and out.reciprocity_error < 2e-3
    assert [s['completed'] for s in seen] == [1, 2]
    for wavelength, s, neff in zip(out.wavelength_um, out.s, out.neff):
        assert abs(np.angle(s[1, 0]*np.exp(-2j*np.pi*neff[0]*1.2/wavelength))) < 5e-3
        assert neff[0] == pytest.approx(waveguide_modes(project, wavelength_um=wavelength)['modes'][0]['neff'], rel=.03)
    # The caller's project keeps its step count, sources and materials.
    assert project.region.steps == 10 and out.steps > 100 and len(project.materials) == 2


def test_ports_that_do_not_fit_are_refused_with_the_reason():
    with pytest.raises(ValueError, match='o1 needs .* along y'):
        device_s_parameters(slab_guide(), PORTS, aperture_um=(3., .5))
    with pytest.raises(ValueError, match='orientation'):
        device_s_parameters(slab_guide(), [dict(name='o1', center_um=(0, 0, 0), orientation=45), PORTS[1]])
    with pytest.raises(ValueError, match='at least two ports'):
        device_s_parameters(slab_guide(), PORTS[:1], aperture_um=WINDOW)
    with pytest.raises(ValueError, match='confinement'):
        device_s_parameters(slab_guide(), PORTS, aperture_um=(.8, .5))
    short = slab_guide()
    short.structures[0].size = (2., .65, 1)
    with pytest.raises(ValueError, match='Exterior material of port o1'):
        device_s_parameters(short, PORTS, aperture_um=WINDOW)
    gold = slab_guide()
    gold.structures[0].material = 'gold'
    with pytest.raises(ValueError, match='nondispersive'):
        waveguide_modes(gold)
    with pytest.raises(ValueError, match='3D'):
        waveguide_modes(Project())


def test_mcp_tools_take_a_layout_to_s_parameters(tmp_path, monkeypatch):
    gdstk = pytest.importorskip('gdstk')
    from test_gds import write
    monkeypatch.setenv('TORCHFDTD_RESULTS', str(tmp_path))
    library = gdstk.Library()
    library.new_cell('guide').add(gdstk.rectangle((0, 9.675), (10, 10.325), layer=1), gdstk.rectangle((0, 0), (1, 1), layer=9),
                                 gdstk.Label('o1', (1, 10), layer=10))
    layout = write(tmp_path, library)
    cell, = tools.inspect_gds(str(layout))['cells']
    assert (cell['name'], cell['geometry_pairs'], cell['text_pairs'], cell['references']) == ('guide', [[1, 0], [9, 0]], [[10, 0]], [])
    guide = cell['bounds_um'][0]
    np.testing.assert_allclose([guide['min'], guide['max']], [[0, 9.675], [10, 10.325]], atol=1e-9)
    assert cell['label_count'] == 1 and cell['labels'][0]['text'] == 'o1' and cell['labels'][0]['position_um'] == pytest.approx([1, 10])
    arguments = dict(layers=[dict(layer=1, datatype=0, z_min=-.5, z_max=.5, material='core')], center_um=(5, 10), name='a guide',
                     materials=[dict(name='core', index=2)], region=slab_guide().region.model_dump(mode='json'))
    with pytest.raises(ValueError, match='Unmapped'):
        tools.project_from_gds(str(layout), 'guide', **arguments)
    made = tools.project_from_gds(str(layout), 'guide', unmapped='report', **arguments)
    assert made['project'] == str(tmp_path / 'mcp' / 'a_guide.json') and made['ignored_geometry'][0]['layer'] == 9
    np.testing.assert_allclose(made['bounds_um'], [[-5, -.325, -.5], [5, .325, .5]], atol=1e-9)
    assert tools.validate_project(made['project'])['cells'] == 36*30*5
    drawn, imported = tools.waveguide_modes(slab_guide().model_dump(mode='json')), tools.waveguide_modes(made['project'])
    assert imported['modes'][0]['neff'] == pytest.approx(drawn['modes'][0]['neff'], abs=1e-6)
    out = tools.device_s_parameters(made['project'], PORTS, [1.55], aperture_um=WINDOW, name='s')
    assert out['power'][0][1][0] == pytest.approx(1, abs=2e-3)
    saved = np.load(out['output'])
    assert saved['s'].shape == (1, 2, 2) and list(saved['port']) == ['o1', 'o2'] and list(saved['port_name']) == ['o1', 'o2']
    np.testing.assert_allclose(np.array(out['s']) @ [1, 1j], saved['s'], atol=1e-7)
    assert out['mesh_um'] == saved['mesh_um'].tolist() and saved['neff'].shape == (1, 2)
    tapered = {**arguments, 'layers': [{**arguments['layers'][0], 'z_min': -.2, 'z_max': .2, 'sidewall_angle_deg': 10}]}
    assert tools.project_from_gds(str(layout), 'guide', unmapped='report', **tapered)['structures'] > 1
    with pytest.raises(ValueError, match='not a GDS file'):
        tools.inspect_gds(made['project'])
    with pytest.raises(ValueError, match='not a saved project'):
        tools.validate_project(str(layout))


def test_a_port_too_close_to_the_pml_names_itself_and_the_room_it_needs():
    project = slab_guide()
    low, _ = project.region.interior_bounds(0)
    step = project.region.axis_steps[0]
    near = [dict(PORTS[0], center_um=(low+5*step, 0, 0)), PORTS[1]]
    with pytest.raises(ValueError, match='Port o1 launches .* two more cells before the PML'):
        device_s_parameters(project, near, aperture_um=WINDOW)
