# GPS-Based Real-Time Location Tracker — MPMC Course Project

A miniature embedded-systems project developed using an Arduino Uno, NEO-6M GPS receiver and SIM800L GSM module.

## Detailed visual case study

**[Open the full project analysis and visual walkthrough](index.html)**

The responsive case-study website includes an architecture diagram, visual references, hardware/component analysis, serial-data workflow, design constraints, advantages, drawbacks, real-world use cases, a risk/evaluation matrix, privacy notes and a proposed improvement roadmap.

The online photographs and diagrams are attributed references showing comparable hardware. They are **not** photographs of this project's own assembled prototype, and the example wiring image is not a verified schematic for this build.

## Confirmed project scope

- Arduino Uno used as the central microcontroller.
- NEO-6M GPS receiver used to obtain location data.
- SIM800L GSM module used to transmit location information remotely.
- UART serial communication used to interface the controller and modules.
- GPS data processing used to extract latitude and longitude.
- Basic checks for GPS signal availability and GSM communication status were described in the project record.

## Evidence and limitations

This portfolio entry is an engineering case study, not a source-code release. The firmware archive, pin-accurate circuit schematic, original prototype photographs, measured field-test logs and receiving dashboard were not available in the material used to prepare this portfolio. The exact remote transport method (for example, SMS versus GPRS) is therefore not claimed. No measured accuracy, update rate, delivery latency or battery-runtime result is invented.

## Important design considerations

- The SIM800L is a 2G GSM/GPRS modem. Network availability depends on the mobile operator, bands and location; do not assume 4G/5G-only service will work with it.
- Cellular transmission creates short high-current peaks, so power integrity and voltage levels must be designed and tested for the exact breakout board.
- GPS performance can degrade indoors, near tall buildings, under cover or where the antenna has a poor view of the sky.
- The Uno has only 2 KB SRAM and one hardware UART, so concurrent serial streams and string buffers require careful design.
- The NEO-6 family is an older u-blox generation; consider a supported GNSS receiver for a new product.
- Location data is sensitive. Use tracking only for devices or property you are authorised to monitor, and use informed consent, access controls and data minimisation.

## Running / viewing

Open `index.html` in a modern browser. The page is self-contained apart from its online reference photographs and external reference links, which require an internet connection.
