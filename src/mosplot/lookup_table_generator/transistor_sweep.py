class TransistorSweep:
    def __init__(self, mos_type, vgs, vds, vbs, length, model=None):
        """
        mos_type   : str ("nmos", "pmos")
        vgs        : tuple (start, stop, step) for gate-source voltage
        vds        : tuple (start, stop, step) for drain-source voltage
        vbs        : tuple (start, stop, step) for bulk-source voltage, or a list or array of
                     the voltages themselves (e.g. close together near zero, wide apart beyond)
        length     : list of channel lengths
        model      : model name in the netlist, when it is not the name the table gives the
                     device (one model characterized with two sets of device parameters)
        """
        self.mos_type = mos_type
        self.vgs = vgs
        self.vds = vds
        self.vbs = vbs
        self.length = length
        self.model = model
