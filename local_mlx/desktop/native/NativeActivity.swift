import AppKit

private final class ActivityHelix:NSView {
    var running=false {didSet{updateTimer()}}
    private var timer:Timer?
    override var isFlipped:Bool{true}
    override func viewDidMoveToWindow(){super.viewDidMoveToWindow();updateTimer()}
    deinit{timer?.invalidate()}
    func updateTimer(){
        timer?.invalidate();timer=nil
        guard running,window != nil,!UserDefaults.standard.bool(forKey:"native-still") else{return}
        timer=Timer.scheduledTimer(withTimeInterval:1.0/20,repeats:true){[weak self] _ in if self?.window?.isVisible == true{self?.needsDisplay=true}}
    }
    private func color(_ t:CGFloat,_ alpha:CGFloat=1)->NSColor {
        let a=(0.76,0.15,0.18),b=(0.79,0.64,0.15),c=(0.24,0.81,0.88)
        let q=Double(t<0.5 ? t*2 : (t-0.5)*2),x=t<0.5 ? a : b,y=t<0.5 ? b : c
        return NSColor(srgbRed:x.0+(y.0-x.0)*q,green:x.1+(y.1-x.1)*q,blue:x.2+(y.2-x.2)*q,alpha:alpha)
    }
    override func draw(_ dirtyRect:NSRect){
        guard bounds.width>0 else{return}
        let phase=running && !UserDefaults.standard.bool(forKey:"native-still") ? Date().timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy:2)/2 : 0
        let width=bounds.width,height=bounds.height
        for strand in [1.0,-1.0] {let path=NSBezierPath();path.lineWidth=1.6
            let pattern:[CGFloat]=strand>0 ? [18,2] : [2,6];path.setLineDash(pattern,count:2,phase:CGFloat(phase)*80*(strand>0 ? -1:1))
            for i in 0...120 {let x=CGFloat(i)/120*width,y=height/2+CGFloat(strand)*sin(Double(i)/120*12*Double.pi)*height*0.38
                if i==0{path.move(to:NSPoint(x:x,y:y))}else{path.line(to:NSPoint(x:x,y:y))}}
            // Stroke small sections in the original red-to-teal sequence.
            for i in 0..<12 {NSGraphicsContext.saveGraphicsState();NSBezierPath(rect:NSRect(x:CGFloat(i)/12*width,y:0,width:width/12+1,height:height)).addClip();color(CGFloat(i)/11).setStroke();path.stroke();NSGraphicsContext.restoreGraphicsState()}
        }
        for i in 0..<24 {let x=(CGFloat(i)+0.5)/24*width,t=(sin((phase-Double(i)*0.065)*2*Double.pi)+1)/2,extent=height*CGFloat(0.08+0.30*t)
            color(x/width,CGFloat(0.25+0.65*t)).setStroke();let p=NSBezierPath();p.lineWidth=1.4;p.move(to:NSPoint(x:x,y:height/2-extent));p.line(to:NSPoint(x:x,y:height/2+extent));p.stroke()}
    }
}

final class NativeOperationView:NSStackView {
    private let heading=label("Operations appear here when started.",16)
    private let subject=label("",13),details=label("",12),phase=label("",12),amount=label("",12),note=label("",12)
    private let progress=NSProgressIndicator(),helix=ActivityHelix()
    override init(frame:NSRect){
        super.init(frame:frame);orientation = .vertical;alignment = .leading;spacing=9;edgeInsets=NSEdgeInsets(top:18,left:20,bottom:18,right:20)
        heading.font=font("FradleyBold",18);addArrangedSubview(heading)
        subject.font=font();addArrangedSubview(subject)
        details.font=mono(12);addArrangedSubview(details)
        helix.translatesAutoresizingMaskIntoConstraints=false;addArrangedSubview(helix);helix.widthAnchor.constraint(equalTo:widthAnchor,constant:-40).isActive=true;helix.heightAnchor.constraint(equalToConstant:46).isActive=true
        progress.style = .bar;progress.minValue=0;progress.maxValue=100;addArrangedSubview(progress);progress.widthAnchor.constraint(equalTo:widthAnchor,constant:-40).isActive=true
        let row=stack(.horizontal,10);row.addArrangedSubview(phase);row.addArrangedSubview(amount);addArrangedSubview(row)
        phase.font=mono(12);amount.font=mono(12);note.font=mono(11);addArrangedSubview(note);note.widthAnchor.constraint(equalTo:widthAnchor,constant:-40).isActive=true
    }
    required init?(coder:NSCoder){fatalError()}
    func update(_ value:[String:Any]){
        guard !value.isEmpty else{heading.stringValue="Operations appear here when started.";subject.stringValue="";details.stringValue="";phase.stringValue="";amount.stringValue="";note.stringValue="";helix.running=false;progress.stopAnimation(nil);return}
        let done=(value["completed"] as? NSNumber)?.doubleValue ?? 0,total=(value["total"] as? NSNumber)?.doubleValue ?? 0
        let running=string(value["status"])=="running",unit=string(value["unit"]).isEmpty ? "steps" : string(value["unit"])
        let percent=total>0 ? max(0,min(100,done/total*100)) : nil
        heading.stringValue=string(value["label"])+(percent.map{String(format:"   %.1f%%",$0)+(unit=="tokens" ? " of token budget" : "")} ?? "")
        subject.stringValue=string(value["model"])
        details.stringValue=[("Source","source"),("Runtime","runtime"),("Destination","destination")].compactMap{title,key -> String? in let v=string(value[key]);return v.isEmpty ? nil : "\(title)   \(v)"}.joined(separator:"\n")
        let end=running ? Date().timeIntervalSince1970 : ((value["updated"] as? NSNumber)?.doubleValue ?? Date().timeIntervalSince1970)
        let elapsed=max(0,end-((value["started"] as? NSNumber)?.doubleValue ?? end))
        if unit=="bytes"{amount.stringValue=total>0 ? String(format:"%.1f / %.1f MB",done/1e6,total/1e6) : String(format:"%.1f MB transferred",done/1e6)}
        else if total>0{amount.stringValue=String(format:"%.0f / %.0f %@",done,total,unit)}
        else{amount.stringValue=done>0 ? String(format:"%.0f %@",done,unit) : String(format:"%.1f s elapsed",elapsed)}
        phase.stringValue=string(value["phase"]);note.stringValue=string(value["detail"])
        progress.isIndeterminate=total<=0
        if total>0{progress.stopAnimation(nil);progress.doubleValue=percent ?? 0}else if running{progress.startAnimation(nil)}else{progress.stopAnimation(nil)}
        if helix.running != running{helix.running=running};helix.needsDisplay=true
    }
    func motionChanged(){helix.updateTimer()}
}
