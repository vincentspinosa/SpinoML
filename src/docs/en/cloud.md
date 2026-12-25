To use the computing power of a cloud machine, SpinoML must run **on that machine**. SpinoML is only a front end, with no back end: whatever computer runs the browser does every computation. So the browser runs on a virtual machine (VM) in the cloud, and your own computer only displays a mirror of the VM's screen, through a remote desktop connection. Every computation then happens on the VM; your computer only sends your clicks and key presses and receives the picture. The same method works with a powerful machine of your own, such as a workstation or a server with a desktop: run the browser on it and connect to its desktop.

## Setting it up {#setup}

1. **Create a virtual machine with a desktop** (a Linux desktop or Windows) from the cloud provider of your choice. Choose its memory and processors for your work (see [Limits today](#/docs/nocode/cloud#limits)).
2. **Install a recent browser** on the VM: Chrome, Edge or Firefox.
3. **Connect to its desktop from your computer** with a remote desktop tool: the provider's own remote desktop or console, Microsoft Remote Desktop (RDP) for a Windows VM, or open-source tools such as xrdp, VNC or Apache Guacamole for a Linux VM. Use an encrypted connection.
4. **Open SpinoML in the VM's browser**: [spinoml.com](https://spinoml.com), or the `index.html` you built (see [Local Usage](#/docs/nocode/local)).
5. **Put your datasets on the VM** (copy them to its disk), and import them from there.

## Your data {#data}

Your datasets and results live in the browser tab on the VM you rent, and are gone when you close it. SpinoML still sends nothing anywhere, but the VM belongs to your cloud provider's infrastructure: its security and privacy terms apply. Download what you want to keep (to the VM's disk, then to your computer) before closing the tab, and stop the VM when you do not use it.

## Limits today {#limits}

SpinoML runs in a browser tab, on the VM as on any computer: a tab's WebAssembly memory is at most 4 GB, and the engine computes on one processor core at a time. A more powerful VM computes faster than a laptop and keeps your own computer free, but it does not yet let you work on much larger datasets, and extra cores are not used yet. Using the full power of a larger machine is the first priority of the Roadmap.
