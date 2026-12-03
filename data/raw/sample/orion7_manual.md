# Orion-7 Field Sensor: Operator Manual (fictional sample document)

## 1. Overview

The Orion-7 is a solar-powered environmental sensor that records air temperature, relative humidity and particulate matter (PM2.5). It transmits readings every 15 minutes over LoRaWAN to a gateway within 8 km line of sight. The internal battery is a 3,400 mAh lithium-iron-phosphate cell that keeps the unit running for 11 days without sunlight.

## 2. Installation

Mount the sensor 1.5 to 2 metres above the ground, facing south in the northern hemisphere. Avoid mounting it directly above asphalt, which inflates temperature readings by up to 3 degrees Celsius on sunny afternoons. Tighten the bracket bolts to 6 N·m. After power-on, the status LED blinks green three times, then once every 10 seconds while it searches for a gateway.

## 3. Error codes

- **E-17**: humidity probe disconnected. Reseat the probe cable and restart.
- **E-42**: battery voltage below 2.9 V. The unit enters deep sleep and stops transmitting until the panel recharges the cell above 3.2 V.
- **E-58**: gateway handshake failed five consecutive times. Check that the device EUI matches the value registered on the network server.
- **E-91**: firmware checksum mismatch. Re-flash firmware version 4.2.1 or later using the USB-C service port.

## 4. Maintenance

Clean the PM2.5 inlet mesh every 90 days with compressed air; never use water, which damages the laser counter. Replace the humidity probe every 24 months, because its accuracy drifts by roughly 2% relative humidity per year. Firmware updates are delivered over the air and install between 02:00 and 04:00 local time to avoid interrupting daytime measurements.

## 5. Warranty

The Orion-7 carries a 36-month limited warranty covering manufacturing defects. Damage from lightning, flooding or opening the sealed battery compartment is not covered. Warranty claims require the serial number printed beneath the mounting bracket, which begins with the prefix OR7-.
