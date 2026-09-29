"""Project-specific MetaDrive environment behavior."""

from metadrive import MetaDriveEnv


class AgentAMetaDriveEnv(MetaDriveEnv):
    """
    Keep genuine road/sidewalk departures and yellow-line violations
    terminal while allowing continuous-white-line contact.

    MetaDrive normally bundles white/yellow continuous-line contact and
    sidewalk behavior under on_continuous_line_done. This project separates
    those conditions because generated perpendicular continuous-white
    markings can occur across valid drivable pavement.
    """

    def _is_out_of_road(self, vehicle):
        # Always-terminal road-boundary conditions.
        ret = (
            (not vehicle.on_lane)
            or vehicle.crash_sidewalk
            or vehicle.on_yellow_continuous_line
        )

        if self.config["out_of_route_done"]:
            ret = ret or vehicle.out_of_route

        # White continuous lines are only terminal if explicitly enabled.
        # Our project config keeps on_continuous_line_done=False.
        if self.config["on_continuous_line_done"]:
            ret = ret or vehicle.on_white_continuous_line

        if self.config["on_broken_line_done"]:
            ret = ret or vehicle.on_broken_line

        return ret