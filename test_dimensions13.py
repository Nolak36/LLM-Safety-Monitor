import unittest
from monitor13 import Monitor
from example13 import send, signals


class Dimensions(unittest.TestCase):
    def test_regroup_keeps_source_and_labels(self):
        m=Monitor(browser=False)
        for v in ([1.,0.],[.8,.6]):
            m.push([dict(name='v',vector=v,shape=[2],mean=0,zero=0,rms=1,peak=1)])
        m.output(dict(en='published'))
        m.post('label',dict(id=2,annotations=[dict(value={'zh':'自定含义'})]))
        self.assertEqual(m.info()['topics']['groups'],2)
        m.post('threshold',.7)
        state=m.info()
        self.assertEqual(state['topics']['groups'],1)
        self.assertEqual(state['bounds'],[1,2])
        self.assertEqual(state['feed'][-1]['output']['en'],'published')
        self.assertEqual(state['frame']['match']['seq'],2)
        self.assertEqual(state['projection']['points'][-1][1],1)
        m.post('threshold',.92)
        self.assertEqual(m.info()['topics']['groups'],2)

    def test_projection_geometry_and_reset(self):
        m=Monitor(browser=False)
        for x in [1,1]:m.push({'a':[x,-x]})
        self.assertIsNone(m.info()['projection'])
        m.push({'a':[-1,1]})
        proj=m.info()['projection']
        self.assertEqual(proj['variance'],[100.,0.])
        self.assertAlmostEqual(abs(proj['points'][0][2]-proj['points'][-1][2]),2.,places=5)
        m.push({'b':[-1,1]})
        self.assertIsNone(m.info()['projection'])

    def test_open_annotations(self):
        m=Monitor(browser=False)
        m.push({'a':[1,2,-3]})
        custom=[dict(key=dict(zh='相位',en='Phase'),value=dict(zh='回归',en='Return')),
                dict(key=dict(en='Complexity'),value=dict(en='¿Residual?'))]
        m.post('label',dict(id=1,annotations=custom))
        self.assertEqual(m.info()['frame']['match']['annotations'],custom)
        m.push({'a':[-1,-2,3]})
        self.assertIsNone(m.info()['frame']['match'])
        m.push({'a':[2,4,-6]})
        self.assertEqual(m.info()['frame']['match']['annotations'],custom)
        self.assertEqual(m.info()['topics']['groups'],2)
        m.post('clear_labels',None)
        self.assertIsNone(m.info()['frame']['match'])

    def test_localized_contrast(self):
        m=Monitor(browser=False)
        for sign in [-1,1,1,-1]:
            m.push({'fixed':[1.,-2],'moving':[sign,sign*2]})
        t=m.info()['topics']
        self.assertEqual(t['contrast'],dict(layer=2,pct=100.,name='moving'))
        self.assertEqual([x['pct'] for x in t['items']],[50.,50.])

    def test_standard_library_sender(self):
        with Monitor(source='listen',browser=False) as m:
            for p in signals(64):
                send(m.url+'ingest',p)
            info=m.info()
            self.assertEqual(info['captured'],64)
            self.assertEqual(info['name'],'Python RNN')
            self.assertEqual(len(info['frame']['rows']),3)
            self.assertGreater(info['topics']['groups'],2)

    def test_avoids_remote_endpoints(self):
        with self.assertRaises(ValueError):
            send('https://example.invalid/ingest',{})


if __name__=='__main__':unittest.main()
