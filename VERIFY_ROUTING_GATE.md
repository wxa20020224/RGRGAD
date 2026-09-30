RoutingGate verification points

1. `routing_gate.parameters()` are included in the Adam optimizer.
2. The augmentation routing matrix may be detached because categorical/multinomial sampling is non-differentiable.
3. `routing_gate.forward_nodes(...)` is recomputed inside the batch with autograd enabled.
4. The resulting node-gate values enter `loss_dict["routing_gate"]`.
5. `loss_dict["routing_gate"]` contributes to `loss_dict["total"]` through `lambda_gate`.
6. `loss_dict["total"]` is backpropagated and followed by `optimizer.step()` / AMP scaler step.
